"""段 0 熱點：Qwen3-VL-8B 視覺端＋語言端 LoRA 微調。只用訓練集真標註（灰階轉偽彩色），段 0 的 9 群公開量測留作獨立檢驗。

在 5090 上以檔案執行：<ROOT>\\envs\\py311\\python.exe -B -X utf8 <本檔> --out runs/vlm_train_ir_r1 [--max-steps 2 --seg0-limit 32 --holdout-limit 64]
設計（11/12 寫進全域指引的「訓練前關卡」逐項回答）：
- 標籤：訓練集 IR 的標註（熱點／正常），完全不用我們任何模型的輸出 → 不循環。
- 可訓練：視覺端後 12 層（15–26）的 attention qkv/proj 與 MLP fc1/fc2、merger 與 deepstack merger（視覺→語言的投影），
  語言端全部 36 層的 q/k/v/o，都加 LoRA；上一版只有語言端 q/v、視覺凍結，看到的東西不會變，所以學不到新線索。
- 輸出：「是」與「否」兩個字的 logit 差 z，用 BCE 訓練，分數可排序、可校準（上一版是 softmax 兩字，擠在 0／1 兩端）。
- 資料：每個 epoch 用全部熱點，正常模組依 --neg-per-pos 重新抽；每張影像每個 epoch 隨機選一種上色（fixed／linear／quantile），
  切圖與提示詞和段 0 推論完全相同。保留 --holdout-frac 的影格（固定種子）不參與訓練，訓練後算保留 AUC，並和未微調的模型比。
- 訓練後對段 0 全部模組打分（原色偽彩色，與零樣本相同），段 0 的 9 群只在之後的檢驗腳本使用。
輸出（不覆寫）：<out>/adapter/、seg0_scores.json（{影像鍵: {物件序: z}}）、summary.json。
只用訓練標註、測試影像與我們自己的預測，不讀任何測試標註。
"""
import argparse
import collections
import functools
import json
import math
import os
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
os.environ.update(HF_HOME=str(ROOT/'cache/hf'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TORCH_HOME=str(ROOT/'cache/torch'))
sys.path.insert(0, str(ROOT/'envs/vlm_adapter_libs_0171'))
sys.path.insert(1, str(ROOT/'code_releases/combo-b111890/src'))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

MODEL, REV = 'Qwen/Qwen3-VL-8B-Instruct', '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
PC_PROMPT = ('這是一張無人機拍攝的太陽能板陣列偽彩色熱影像的局部：白色與黃色最熱，紅色與橘色次之，紫色與黑色最冷。'
             '綠框框住的是一片太陽能模組。請判斷綠框內的模組是否有比周圍模組明顯更熱的熱點或發熱區域。只回答「是」或「否」。')
TARGETS = (r'.*visual\.blocks\.(1[5-9]|2[0-6])\.(attn\.qkv|attn\.proj|mlp\.linear_fc1|mlp\.linear_fc2)'
           r'|.*visual\.(merger|deepstack_merger_list\.\d+)\.linear_fc[12]'
           r'|.*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)')
MODES = ('fixed', 'linear', 'quantile')


def load(p):
    return json.loads(pathlib.Path(p).read_text(encoding='utf-8'))


def crop(img, quad, color=(0, 255, 0), ctx=2.0, size=448):
    q = np.asarray(quad, np.float32)
    x0, y0 = q.min(0); x1, y1 = q.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; side = max(x1 - x0, y1 - y0, 8.0) * ctx
    X0, Y0 = int(round(cx - side / 2)), int(round(cy - side / 2)); S = int(round(side))
    H, W = img.shape[:2]; pad = np.zeros((S, S, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(X0, 0), max(Y0, 0), min(X0 + S, W), min(Y0 + S, H)
    if sx1 > sx0 and sy1 > sy0:
        pad[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0] = img[sy0:sy1, sx0:sx1]
    out = cv2.resize(pad, (size, size), interpolation=cv2.INTER_AREA if S > size else cv2.INTER_CUBIC)
    qq = ((q - [X0, Y0]) * (size / S)).round().astype(np.int32)
    cv2.polylines(out, [qq], True, color, 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/vlm_train_ir_r1')
    ap.add_argument('--epochs', type=int, default=3); ap.add_argument('--neg-per-pos', type=float, default=2.0)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--micro', type=int, default=4); ap.add_argument('--accum', type=int, default=4)
    ap.add_argument('--r', type=int, default=16); ap.add_argument('--holdout-frac', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--batch-infer', type=int, default=16)
    ap.add_argument('--max-steps', type=int, default=0); ap.add_argument('--seg0-limit', type=int, default=0); ap.add_argument('--holdout-limit', type=int, default=0)
    a = ap.parse_args()
    out = ROOT/a.out
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    from spkit.data.ironbow import IronbowLUT, stretch_for_palette
    from spkit.data.labelme import load_train_gt
    from spkit.data.splits import load_groups
    train_root = ROOT/'data/train/9_16_train_set/train'
    groups = load_groups(str(ROOT/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
    gt = load_train_gt(str(train_root), modalities=('IR',))
    rng = random.Random(a.seed)
    frames = sorted(gt); rng.shuffle(frames)
    n_hold = int(round(len(frames) * a.holdout_frac)); hold = set(frames[:n_hold])
    items = [(k, j, o['label'] == 'hotspot') for k in sorted(gt) for j, o in enumerate(gt[k]) if len(o['points']) >= 3]
    tr_pos = [x for x in items if x[0] not in hold and x[2]]; tr_neg = [x for x in items if x[0] not in hold and not x[2]]
    ho = [x for x in items if x[0] in hold]
    ho_pos = [x for x in ho if x[2]]; ho_neg = [x for x in ho if not x[2]]; rng.shuffle(ho_neg)
    ho_set = ho_pos + ho_neg[:max(1500, 3 * len(ho_pos))]
    if a.holdout_limit:
        ho_set = (ho_pos[:a.holdout_limit // 2] + ho_neg[:a.holdout_limit // 2])
    det = load(ROOT/'runs/submit/v5c/det_ir.json')['pred']
    seg0 = [(k, i) for k in sorted(load(ROOT/'runs/selftrain_seg0_r2/summary.json')['fold_of_frame']) for i in range(len(det[k]))]
    if a.seg0_limit:
        seg0 = seg0[:a.seg0_limit]
    print('[setup]', json.dumps({'frames': len(frames), 'holdout_frames': n_hold, 'train_pos': len(tr_pos), 'train_neg_pool': len(tr_neg),
                                 'holdout_eval': len(ho_set), 'holdout_pos': sum(x[2] for x in ho_set), 'seg0': len(seg0),
                                 'groups_train_pos': dict(collections.Counter(groups.get(pathlib.Path(k).stem, '?') for k, _, _ in tr_pos))}), flush=True)

    import torch
    import torch.nn.functional as F
    from PIL import Image
    from peft import LoraConfig, get_peft_model
    from sklearn.metrics import roc_auc_score
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    lut = IronbowLUT.load(str(ROOT/'data/derived/ironbow_lut.json'))
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV, local_files_only=True)
    proc.tokenizer.padding_side = 'left'
    yes = proc.tokenizer.encode('是', add_special_tokens=False); no = proc.tokenizer.encode('否', add_special_tokens=False)
    if len(yes) != 1 or len(no) != 1:
        raise SystemExit('yes/no must each be a single token')
    test_root = ROOT/'data/test/9_30_test_set'

    @functools.lru_cache(maxsize=24)
    def train_img(key, mode):
        g0 = cv2.imread(str(train_root/'IR'/'image'/pathlib.Path(key).name), cv2.IMREAD_GRAYSCALE)
        if g0 is None:
            raise FileNotFoundError(key)
        g = g0 if mode == 'fixed' else stretch_for_palette(g0, 0.009, mode=mode)
        return lut.colorize(g, 90)

    @functools.lru_cache(maxsize=24)
    def test_img(key):
        im = cv2.imread(str(test_root/key), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(key)
        return im

    def encode(ims_bgr):
        ims = [Image.fromarray(cv2.cvtColor(x, cv2.COLOR_BGR2RGB)) for x in ims_bgr]
        msgs = [[{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PC_PROMPT}]}] for _ in ims]
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        return {k: v.cuda() for k, v in proc(text=texts, images=ims, return_tensors='pt', padding=True).items()}

    def zscore(model, ims_bgr):
        lg = model(**encode(ims_bgr), use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        return lg[:, yes[0]] - lg[:, no[0]]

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
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); model.enable_input_require_grads()

    def holdout_auc(use_adapter):
        model.eval(); zs = []
        with torch.inference_mode():
            for s in range(0, len(ho_set), a.batch_infer):
                b = ho_set[s:s + a.batch_infer]
                ims = [crop(train_img(k, 'quantile'), gt[k][j]['points']) for k, j, _ in b]
                if use_adapter:
                    zs += zscore(model, ims).cpu().tolist()
                else:
                    with model.disable_adapter():
                        zs += zscore(model, ims).cpu().tolist()
        y = [x[2] for x in ho_set]
        return float(roc_auc_score(y, zs)) if any(y) and not all(y) else float('nan')

    auc_base = holdout_auc(False)
    print(f'[holdout] base AUC={auc_base:.4f} n={len(ho_set)}', flush=True)

    def epoch_batches(ep):
        r = random.Random(a.seed * 1000 + ep)
        negs = r.sample(tr_neg, min(len(tr_neg), int(round(a.neg_per_pos * len(tr_pos)))))
        by_frame = collections.defaultdict(list)
        for x in tr_pos + negs:
            by_frame[x[0]].append(x)
        fr = list(by_frame); r.shuffle(fr)
        seq = []
        for k in fr:
            mode = r.choice(MODES)
            xs = by_frame[k]; r.shuffle(xs)
            seq += [(k, j, lab, mode) for k, j, lab in xs]
        return [seq[s:s + a.micro] for s in range(0, len(seq), a.micro)]

    n_micro = sum(len(epoch_batches(e)) for e in range(a.epochs))
    total = math.ceil(n_micro / a.accum)
    if a.max_steps:
        total = min(total, a.max_steps)
    warm = max(1, int(total * 0.05))
    opt = torch.optim.AdamW([p for _, p in trainable], lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.1, 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1)))))
    pos_w = torch.tensor(a.neg_per_pos, device='cuda')
    torch.cuda.reset_peak_memory_stats(); step = 0; t0 = time.time(); losses = []; logs = []
    model.train()
    for ep in range(a.epochs):
        mbs = epoch_batches(ep)
        for s in range(0, len(mbs), a.accum):
            opt.zero_grad(set_to_none=True)
            group = mbs[s:s + a.accum]
            for mb in group:
                ims = []
                for k, j, lab, mode in mb:
                    im = crop(train_img(k, mode), gt[k][j]['points'])
                    ims.append(im[:, ::-1].copy() if random.random() < 0.5 else im)
                y = torch.tensor([float(lab) for _, _, lab, _ in mb], device='cuda')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    z = zscore(model, ims)
                loss = F.binary_cross_entropy_with_logits(z, y, pos_weight=pos_w)
                if not torch.isfinite(loss):
                    raise SystemExit('nonfinite loss')
                (loss / len(group)).backward(); losses.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0); opt.step(); sched.step(); step += 1
            if step == 1 or step % 20 == 0 or step == total:
                msg = (f'[ep {ep} step {step}/{total}] loss={np.mean(losses[-a.accum * 20:]):.4f} lr={sched.get_last_lr()[0]:.2e} '
                       f'{time.time() - t0:.0f}s peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GB')
                print(msg, flush=True); logs.append(msg)
            if step >= total:
                break
        if step >= total:
            break
    train_s = time.time() - t0
    auc_tuned = holdout_auc(True)
    print(f'[holdout] tuned AUC={auc_tuned:.4f} (base {auc_base:.4f})', flush=True)
    model.eval(); scores = collections.defaultdict(dict); t1 = time.time()
    with torch.inference_mode():
        for s in range(0, len(seg0), a.batch_infer):
            b = seg0[s:s + a.batch_infer]
            z = zscore(model, [crop(test_img(k), det[k][i]['points']) for k, i in b]).cpu().tolist()
            for (k, i), v in zip(b, z):
                scores[k][i] = round(float(v), 5)
            if (s // a.batch_infer) % 100 == 0:
                print(f'[seg0 {s + len(b)}/{len(seg0)}] {time.time() - t1:.0f}s', flush=True)
    out.mkdir(parents=True)
    model.save_pretrained(out/'adapter', save_embedding_layers=False)
    (out/'seg0_scores.json').write_text(json.dumps(scores, ensure_ascii=False), encoding='utf-8')
    (out/'summary.json').write_text(json.dumps({'args': vars(a), 'targets': TARGETS, 'holdout_auc_base': auc_base, 'holdout_auc_tuned': auc_tuned,
                                                'train_seconds': round(train_s), 'steps': step, 'logs': logs, 'model': MODEL, 'revision': REV,
                                                'prompt': PC_PROMPT}, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'[done] steps={step} holdout_auc base={auc_base:.4f} tuned={auc_tuned:.4f} seg0={len(seg0)}', flush=True)


if __name__ == '__main__':
    main()
