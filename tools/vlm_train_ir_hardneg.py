"""v3b（11/25）：Qwen3-VL-8B 視覺＋語言 LoRA 微調，負例放進原模型自己說錯的正常板子（困難負例）並加權；依航次留出驗證。

在 5090 上以檔案執行（release 資料夾內）：
  <ROOT>\\envs\\py311\\python.exe -B -X utf8 tools/vlm_train_ir_hardneg.py --out runs/research_20261125/vlm_v3b/F1_hn_s0 \\
      --mining <第一階段輸出 JSON> --holdout G03,G07,G10 --arm hn --seed 0
和 11/12 的 tools/vlm_train_ir_seg0.py 相同：LoRA 範圍（視覺 15–26 層、merger、語言 q/k/v/o，r16）、z＝logit[是]−logit[否] 接 BCE、
AdamW 1e-4、5% 暖身＋cosine、梯度裁切 1.0、梯度檢查點、bf16。不同：
- 渲染：訓練影像先縮到板子中位約 36 px（只縮小），再用段 0 式上色（render_he_pseudocolor，q95、色度 1/4），綠框畫在板子邊上（BX0）。
  第一階段挖困難負例用的也是這個渲染；每次訓練前用不掛 adapter 的模型重打 64 個樣本，和第一階段的 z 比，差超過 0.5 就停。
- 負例：spkit.vlm_hardneg.epoch_samples。ctrl＝隨機正常；hn＝困難負例全放（權重 ×hn_weight）＋隨機正常補足。兩組負例總權重相同。
- 驗證：留出航次（--holdout）的第一階段樣本全部重打；段 0 已量群那 1,484 個鍵（真實偽彩色、BX0）重打。全部存原始 z。
- 亂數：random、numpy、torch（LoRA 初始化、dropout）、翻轉都由 --seed 決定。
- 不存 adapter（D: 空間不足）；只寫 <out>/result.json（不覆寫）。
只讀訓練標註、測試影像與我們自己的偵測框，不讀任何測試標註。
"""
import argparse
import collections
import functools
import json
import math
import os
import pathlib
import random
import shutil
import sys
import time

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
REL = pathlib.Path(__file__).resolve().parents[1]
os.environ.update(HF_HOME=str(ROOT/'cache/hf'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TORCH_HOME=str(ROOT/'cache/torch'))
sys.path.insert(0, str(ROOT/'envs/vlm_adapter_libs_0171'))
sys.path.insert(1, str(REL/'src'))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

MODEL, REV = 'Qwen/Qwen3-VL-8B-Instruct', '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
PC_PROMPT = ('這是一張無人機拍攝的太陽能板陣列偽彩色熱影像的局部：白色與黃色最熱，紅色與橘色次之，紫色與黑色最冷。'
             '綠框框住的是一片太陽能模組。請判斷綠框內的模組是否有比周圍模組明顯更熱的熱點或發熱區域。只回答「是」或「否」。')
TARGETS = (r'.*visual\.blocks\.(1[5-9]|2[0-6])\.(attn\.qkv|attn\.proj|mlp\.linear_fc1|mlp\.linear_fc2)'
           r'|.*visual\.(merger|deepstack_merger_list\.\d+)\.linear_fc[12]'
           r'|.*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)')


def load(p):
    return json.loads(pathlib.Path(p).read_text(encoding='utf-8'))


def crop(img, quad, ctx=2.0, size=448):
    q = np.asarray(quad, np.float32)
    x0, y0 = q.min(0); x1, y1 = q.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; side = max(x1 - x0, y1 - y0, 8.0) * ctx
    X0, Y0 = int(round(cx - side / 2)), int(round(cy - side / 2)); S = int(round(side))
    H, W = img.shape[:2]; pad = np.zeros((S, S, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(X0, 0), max(Y0, 0), min(X0 + S, W), min(Y0 + S, H)
    if sx1 > sx0 and sy1 > sy0:
        pad[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0] = img[sy0:sy1, sx0:sx1]
    out = cv2.resize(pad, (size, size), interpolation=cv2.INTER_AREA if S > size else cv2.INTER_CUBIC)
    qq = (q - [X0, Y0]) * (size / S)
    cv2.polylines(out, [np.round(qq).astype(np.int32)], True, (0, 255, 0), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--mining', required=True, help='第一階段輸出 JSON（train: [航次, 類型, 影像鍵, 物件序, 縮放, z]；seg0_base: {鍵: z}）')
    ap.add_argument('--holdout', required=True, help='逗號分隔的留出航次')
    ap.add_argument('--arm', required=True, choices=('ctrl', 'hn'))
    ap.add_argument('--hn-weight', type=float, default=2.0); ap.add_argument('--hn-zmin', type=float, default=0.0)
    ap.add_argument('--epochs', type=int, default=3); ap.add_argument('--neg-per-pos', type=float, default=2.0)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--micro', type=int, default=4); ap.add_argument('--accum', type=int, default=4)
    ap.add_argument('--r', type=int, default=16); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--batch-infer', type=int, default=16)
    ap.add_argument('--max-steps', type=int, default=0); ap.add_argument('--eval-limit', type=int, default=0)
    ap.add_argument('--scale-mode', default='fixed', choices=('fixed', 'multi'),
                    help='fixed：訓練影像都縮到板子中位 36 px（原行為）；multi：每張每個 epoch 隨機縮到 --scale-min～--scale-max px（對數均勻、只縮小；11/25 multiscale）')
    ap.add_argument('--scale-min', type=float, default=30.0); ap.add_argument('--scale-max', type=float, default=120.0)
    ap.add_argument('--eval-targets', default='', help='逗號分隔的板子像素：留出列另外依這些尺度重畫打分，存 held_by_target（例如 36,47,120）')
    ap.add_argument('--pos-flights', default='', help='逗號分隔：正例只取這些航次的熱點（其他航次的熱點不進訓練，也不當負例；11/26 電池片型正例）')
    ap.add_argument('--pos-balance', default='none', choices=('none', 'entity'),
                    help='entity：每個 epoch 照實體平衡抽同樣數量的正例（每片實體機率相同、有放回；11/25 強版本）')
    ap.add_argument('--entity-json', default='', help='--pos-balance entity 用的實體表（鍵＝影格|標註編號，build_hot_entities.py 不加 --manifest）')
    ap.add_argument('--seg0-rerender', default='', help='（11/25 11:58 登記）給第一步零樣本重畫的輸出 JSON（rerender_base）：訓練後也對段 0 鍵改走訓練路徑重畫'
                                                         '（lut.to_gray → 縮到約 36 px → 段 0 式上色 → BX0）打分，存 seg0_rerender；並用不掛 adapter 重打 64 個和它比一致性')
    a = ap.parse_args()
    out = ROOT/a.out
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    random.seed(a.seed); np.random.seed(a.seed)
    from spkit.data.ironbow import IronbowLUT, is_colored, render_he_pseudocolor
    from spkit.data.labelme import load_train_gt
    from spkit.data.splits import load_groups
    from spkit.vlm_hardneg import balanced_positive_sample, epoch_samples, hard_negative_ids
    train_root = ROOT/'data/train/9_16_train_set/train'
    test_root = ROOT/'data/test/9_30_test_set'
    groups = load_groups(str(ROOT/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
    gt = load_train_gt(str(train_root), modalities=('IR',))
    mining = load(a.mining)
    hold = {g.strip() for g in a.holdout.split(',') if g.strip()}
    grp = lambda k: groups.get(pathlib.Path(k).stem, '?')  # noqa: E731
    present = {grp(k) for k in gt}
    if not hold <= present:
        raise SystemExit(f'unknown holdout groups {sorted(hold - present)}')
    train_groups = present - hold
    items = {f'{k}|{j}': (k, j, o['label'] == 'hotspot') for k in sorted(gt) for j, o in enumerate(gt[k])
             if len(o['points']) >= 3 and o['label'] in ('hotspot', 'solar_panel')}
    pos = sorted(i for i, (k, j, h) in items.items() if h and grp(k) in train_groups)
    if a.pos_flights:
        keep = {g.strip() for g in a.pos_flights.split(',') if g.strip()}
        if not keep <= present:
            raise SystemExit(f'unknown --pos-flights {sorted(keep - present)}')
        pos = [i for i in pos if grp(items[i][0]) in keep]
        if not pos:
            raise SystemExit('--pos-flights leaves no training positives')
    pool = sorted(i for i, (k, j, h) in items.items() if not h and grp(k) in train_groups)
    hard = hard_negative_ids(mining['train'], train_groups, a.hn_zmin)
    missing = hard - set(pool)
    if missing:
        raise SystemExit(f'{len(missing)} hard negatives not in the training pool, e.g. {sorted(missing)[:3]}')
    held = [r for r in mining['train'] if r[0] in hold]
    seg0 = sorted(mining['seg0_base'])
    if a.eval_limit:
        held = held[:a.eval_limit]; seg0 = seg0[:a.eval_limit]
    n_neg = int(round(a.neg_per_pos * len(pos)))
    ent_of = None
    if a.pos_balance == 'entity':
        if not a.entity_json:
            raise SystemExit('--pos-balance entity needs --entity-json')
        ent_map = load(a.entity_json)
        ent_of = {}
        for i in pos:
            k, j, _ = items[i]
            e = ent_map.get(f'{pathlib.Path(k).stem}|{j}')
            if e is not None:
                ent_of[i] = e
        if len(ent_of) != len(pos):
            raise SystemExit(f'{len(pos) - len(ent_of)} positives have no entity in {a.entity_json}')
    setup = {'pos_balance': a.pos_balance, 'pos_entities': len(set(ent_of.values())) if ent_of else None,'train_groups': sorted(train_groups), 'holdout': sorted(hold), 'train_pos': len(pos), 'neg_pool': len(pool), 'hard': len(hard),
             'hard_by_group': dict(collections.Counter(grp(i.rsplit('|', 1)[0]) for i in hard)), 'n_neg_per_epoch': n_neg,
             'held_rows': len(held), 'held_hot': sum(1 for r in held if r[1] == 'hot'), 'seg0_keys': len(seg0)}
    print('[setup]', json.dumps(setup, ensure_ascii=False), flush=True)

    import torch
    import torch.nn.functional as F
    from PIL import Image
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    lut = IronbowLUT.load(str(ROOT/'data/derived/ironbow_lut.json'))
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV, local_files_only=True)
    proc.tokenizer.padding_side = 'left'
    yes = proc.tokenizer.encode('是', add_special_tokens=False); no = proc.tokenizer.encode('否', add_special_tokens=False)
    if len(yes) != 1 or len(no) != 1:
        raise SystemExit('yes/no must each be a single token')

    @functools.lru_cache(maxsize=32)
    def train_frame(key, target=36.0):
        g0 = cv2.imread(str(train_root/'IR'/'image'/pathlib.Path(key).name), cv2.IMREAD_GRAYSCALE)
        if g0 is None:
            raise FileNotFoundError(key)
        sides = [math.sqrt(max(1.0, abs(cv2.contourArea(np.array(o['points'], np.float32))))) for o in gt[key]]
        s = min(1.0, float(target) / float(np.median(sides))) if sides else 1.0
        gi = cv2.resize(g0, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1.0 else g0
        return render_he_pseudocolor(gi, lut.palette, 95, 4), s

    def train_crop(key, j, target=36.0):
        col, s = train_frame(key, float(target))
        return crop(col, np.array(gt[key][j]['points'], np.float32) * s)

    @functools.lru_cache(maxsize=32)
    def test_img(key):
        im = cv2.imread(str(test_root/key), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(key)
        return im

    det = load(ROOT/'runs/submit/v5c/det_ir.json')['pred']

    def encode(ims_bgr):
        ims = [Image.fromarray(cv2.cvtColor(x, cv2.COLOR_BGR2RGB)) for x in ims_bgr]
        msgs = [[{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PC_PROMPT}]}] for _ in ims]
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        return {k: v.cuda() for k, v in proc(text=texts, images=ims, return_tensors='pt', padding=True).items()}

    def zscore(model, ims_bgr):
        lg = model(**encode(ims_bgr), use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        return lg[:, yes[0]] - lg[:, no[0]]

    def score(model, crops_fn, keys, adapter=True):
        model.eval(); zs = []
        with torch.inference_mode():
            for s in range(0, len(keys), a.batch_infer):
                ims = [crops_fn(x) for x in keys[s:s + a.batch_infer]]
                if adapter:
                    zs += zscore(model, ims).cpu().tolist()
                else:
                    with model.disable_adapter():
                        zs += zscore(model, ims).cpu().tolist()
        return [round(float(v), 6) for v in zs]

    @functools.lru_cache(maxsize=32)
    def test_rerender(key):
        im = test_img(key)
        g = lut.to_gray(im) if is_colored(im) else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        sides = [math.sqrt(max(1.0, abs(cv2.contourArea(np.array(o['points'], np.float32))))) for o in det[key]]
        s = min(1.0, 36.0 / float(np.median(sides))) if sides else 1.0
        gi = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1.0 else g
        return render_he_pseudocolor(gi, lut.palette, 95, 4), s

    def seg0_rr_crop(k):
        img, i = k.rsplit('|', 1)
        col, s = test_rerender(img)
        return crop(col, np.array(det[img][int(i)]['points'], np.float32) * s)

    held_crop = lambda r: train_crop(r[2], int(r[3]))  # noqa: E731
    seg0_crop = lambda k: crop(test_img(k.rsplit('|', 1)[0]), det[k.rsplit('|', 1)[0]][int(k.rsplit('|', 1)[1])]['points'])  # noqa: E731

    base = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, revision=REV, local_files_only=True, dtype=torch.bfloat16,
                                                           attn_implementation='sdpa').cuda()
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, target_modules=TARGETS, bias='none'))
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not trainable or any('lora_' not in n for n, _ in trainable):
        raise SystemExit('unexpected trainable parameters')
    n_vis = sum(p.numel() for n, p in trainable if '.visual.' in n); n_txt = sum(p.numel() for n, p in trainable if '.language_model.' in n)
    if n_vis == 0 or n_txt == 0:
        raise SystemExit(f'LoRA must cover both vision and language (vision {n_vis}, language {n_txt})')
    print(f'[lora] tensors={len(trainable)} vision_params={n_vis} language_params={n_txt}', flush=True)

    # 渲染一致性：不掛 adapter 重打 64 個留出樣本與 64 個段 0 鍵，和第一階段的 z 比
    chk_h = held[:64]; chk_s = seg0[:64]
    zh = score(model, held_crop, chk_h, adapter=False); zs0 = score(model, seg0_crop, chk_s, adapter=False)
    d_h = max(abs(x - float(r[5])) for x, r in zip(zh, chk_h)) if chk_h else 0.0
    d_s = max(abs(x - float(mining['seg0_base'][k])) for x, k in zip(zs0, chk_s)) if chk_s else 0.0
    print(f'[consistency] max |z_base - z_stage1| held={d_h:.4f} seg0={d_s:.4f}', flush=True)
    if d_h > 0.5 or d_s > 0.5:
        raise SystemExit('rendering differs from stage 1; refusing to train')
    rr_base = load(a.seg0_rerender)['rerender_base'] if a.seg0_rerender else None
    d_r = None
    if rr_base is not None:
        zr = score(model, seg0_rr_crop, chk_s, adapter=False)
        d_r = max(abs(x - float(rr_base[k])) for x, k in zip(zr, chk_s)) if chk_s else 0.0
        print(f'[consistency] max |z_base - z_rerender_gate| seg0_rerender={d_r:.4f}', flush=True)
        if d_r > 0.5:
            raise SystemExit('re-rendering differs from the zero-shot gate run; refusing to train')

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); model.enable_input_require_grads()

    def epoch_batches(ep):
        r = random.Random(a.seed * 1000 + ep)
        pos_ep = balanced_positive_sample(pos, ent_of, len(pos), random.Random(a.seed * 1000 + ep + 777)) if ent_of else pos
        samp = epoch_samples(pos_ep, pool, hard, n_neg, a.arm, a.hn_weight, r)
        by_frame = collections.defaultdict(list)
        for iid, y, w in samp:
            by_frame[iid.rsplit('|', 1)[0]].append((iid, y, w))
        fr = sorted(by_frame); r.shuffle(fr)
        seq = []
        for k in fr:
            xs = by_frame[k]; r.shuffle(xs); seq += xs
        return [seq[s:s + a.micro] for s in range(0, len(seq), a.micro)]

    n_micro = sum(len(epoch_batches(e)) for e in range(a.epochs))
    total = math.ceil(n_micro / a.accum)
    if a.max_steps:
        total = min(total, a.max_steps)
    warm = max(1, int(total * 0.05))
    opt = torch.optim.AdamW([p for _, p in trainable], lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.1, 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1)))))
    torch.cuda.reset_peak_memory_stats(); step = 0; t0 = time.time(); losses = []; logs = []
    model.train()
    for ep in range(a.epochs):
        mbs = epoch_batches(ep)
        flip = random.Random(a.seed * 7919 + ep)
        scale_rng = random.Random(a.seed * 31337 + ep)
        frame_target = {}
        for s in range(0, len(mbs), a.accum):
            opt.zero_grad(set_to_none=True)
            group = mbs[s:s + a.accum]
            for mb in group:
                ims = []
                for iid, y, w in mb:
                    k, j = iid.rsplit('|', 1)
                    if a.scale_mode == 'multi':
                        if k not in frame_target:
                            frame_target[k] = round(math.exp(scale_rng.uniform(math.log(a.scale_min), math.log(a.scale_max))))
                        im = train_crop(k, int(j), frame_target[k])
                    else:
                        im = train_crop(k, int(j))
                    ims.append(im[:, ::-1].copy() if flip.random() < 0.5 else im)
                y = torch.tensor([float(t[1]) for t in mb], device='cuda')
                wt = torch.tensor([float(t[2]) for t in mb], device='cuda')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    z = zscore(model, ims)
                loss = (F.binary_cross_entropy_with_logits(z, y, reduction='none') * wt).mean()
                if not torch.isfinite(loss):
                    raise SystemExit('nonfinite loss')
                (loss / len(group)).backward(); losses.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0); opt.step(); sched.step(); step += 1
            if step == 1 or step % 20 == 0 or step == total:
                msg = (f'[ep {ep} step {step}/{total}] loss={np.mean(losses[-a.accum * 20:]):.4f} lr={sched.get_last_lr()[0]:.2e} '
                       f'{time.time() - t0:.0f}s peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB')
                print(msg, flush=True); logs.append(msg)
            if step >= total:
                break
        if step >= total:
            break
    train_s = time.time() - t0
    t1 = time.time()
    z_held = score(model, held_crop, held)
    z_seg0 = score(model, seg0_crop, seg0)
    z_rr = score(model, seg0_rr_crop, seg0) if rr_base is not None else None
    held_by_target = {}
    for tgt in [float(x) for x in a.eval_targets.split(',') if x.strip()]:
        held_by_target[str(int(tgt))] = score(model, lambda r, t=tgt: train_crop(r[2], int(r[3]), t), held)
    print(f'[eval] held={len(held)} seg0={len(seg0)} rerender={0 if z_rr is None else len(z_rr)} {time.time() - t1:.0f}s', flush=True)
    out.mkdir(parents=True)
    res = {'args': vars(a), 'setup': setup, 'targets': TARGETS, 'model': MODEL, 'revision': REV, 'prompt': PC_PROMPT,
           'consistency': {'held_max_abs': d_h, 'seg0_max_abs': d_s}, 'train_seconds': round(train_s), 'steps': step, 'logs': logs,
           'peak_gib': round(torch.cuda.max_memory_allocated() / 2**30, 2),
           'held': [[r[0], r[1], r[2], int(r[3]), float(r[5]), z] for r, z in zip(held, z_held)],
           'seg0': {k: z for k, z in zip(seg0, z_seg0)}, 'free_gb_after': round(shutil.disk_usage(str(ROOT)).free / 1e9, 3)}
    if held_by_target:
        res['held_by_target'] = held_by_target
    if z_rr is not None:
        res['seg0_rerender'] = {k: z for k, z in zip(seg0, z_rr)}
        res['consistency']['seg0_rerender_max_abs'] = d_r
    (out/'result.json').write_text(json.dumps(res, ensure_ascii=False), encoding='utf-8')
    print(f'[done] steps={step} train={train_s:.0f}s held={len(held)} seg0={len(seg0)}', flush=True)


if __name__ == '__main__':
    main()
