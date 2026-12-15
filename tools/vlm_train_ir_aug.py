"""擴增比較版（12/03 晚）：由 vlm_train_ir_gray.py 複製，只用 --question examples，另加
- --aug none|gray|colour：訓練待判題以固定種子（機率 --aug-p，預設 0.5）改用段 0 式渲染（整張縮到板子邊長中位 42～52 px、模糊 σ 0～0.9、
  render_he_pseudocolor 等化上色＋色度 1/4＋JPEG q95、框內縮 0～4%）；gray＝再用 Ironbow 查表轉回灰階（測試 1），colour＝保持彩色（測試 2）。
  示範圖一律官方灰階原圖。none＝和原程式相同（對照；原灰階留出分數應重現 examples_f*_s0）。
- 留出折每片板子在三種渲染下都打分：原灰階（held）、段 0 式彩色（held_seg0c）、段 0 式轉回灰階（held_seg0g）；段 0 式參數固定 T47、σ0.45、內縮 3%。
結果只寫在 runs/research_20261203/vlm_aug_folds 的新子目錄。以下為原程式說明。

灰階 VLM（12/02 登記，docs/ops/experiments.md）：Qwen3-VL-8B 視覺＋語言 LoRA，在官方灰階訓練影像的原解析度上訓練與打分，
目標是測試集的灰階航段（不是段 0）。依四折留出（tools/make_split_gray4.py），留出折的每一片板子都打分。

在 5090 上以檔案執行：
  <ROOT>\\envs\\py311\\python.exe -B -X utf8 <release>\\vlm_train_ir_gray.py --code <ROOT>\\code_releases\\vlmhn-5bd76ec\\src \\
      --split-json <ROOT>\\data\\derived\\split_gray4.json --fold 3 --neg-per-pos 6 --out runs/research_20261202/vlm_gray4/none_f3_s0
和 tools/vlm_train_ir_hardneg.py（11/25）相同：模型與版本、LoRA 範圍（視覺 15–26 層、merger、語言 q/k/v/o，r16）、
z＝logit[是]−logit[否] 接 BCE、AdamW 1e-4、5% 暖身＋cosine、梯度裁切 1.0、梯度檢查點、bf16、
裁切（板子外框 2 倍、448 px、綠框畫在板子邊上）、水平翻轉、同一張影格的樣本排在一起。不同：
- 渲染：直接從灰階原影格裁切，不先縮小、不上色。預設 heat 問同片是否有局部較熱；這是外觀線索，不是官方類別的定義。
- --question direct／examples：改問官方是否標熱點；examples 每題帶一對訓練側的官方正負示範，另需 --entity-json。
  這兩種只做留出，取樣預設每個正例配六個負例，更新次數逐輪計算，結果須另存在 runs/research_20261203/vlm_gray_labels 的子目錄。
- --check-batch：走同一個訓練／評分組批入口，在 CPU 核對逐題張量和目標排程，不帶 --out、不載入模型或讀測試圖。
- 折：--split-json＋--fold（整數；0＝全部訓練、沒有留出）。
- 負例：每個 epoch 從訓練折的正常板子隨機抽 neg_per_pos×正例數（spkit.vlm_hardneg.epoch_samples 的 ctrl）；
  正例可選實體平分（--pos-balance entity，實體表鍵＝影格|GT 編號）。
- 驗證：留出折的每一片板子（GT 多邊形，熱點與正常）都打分，存原始 z（不捨入）。
- --test-gray：另對測試集灰階影格（is_colored 為否）上 v5c 偵測框的每一片打分（只在登記的關卡通過後才用）。
不存 adapter；只寫 <out>/result.json（不覆寫）。只讀訓練標註、測試影像與我們自己的偵測框，不讀任何測試標註。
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
os.environ.update(HF_HOME=str(ROOT/'cache/hf'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TORCH_HOME=str(ROOT/'cache/torch'))
sys.path.insert(0, str(ROOT/'envs/vlm_adapter_libs_0171'))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

MODEL, REV = 'Qwen/Qwen3-VL-8B-Instruct', '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
GRAY_PROMPT = ('這是一張無人機拍攝的太陽能板陣列灰階熱影像的局部：越亮越熱，越暗越冷。綠框框住的是一片太陽能模組。'
               '請判斷綠框內的這片模組裡，是否有局部區域（例如某幾格電池片或一個點）比同一片模組的其他地方明顯更熱、更亮。'
               '只回答「是」或「否」。')
TARGETS = (r'.*visual\.blocks\.(1[5-9]|2[0-6])\.(attn\.qkv|attn\.proj|mlp\.linear_fc1|mlp\.linear_fc2)'
           r'|.*visual\.(merger|deepstack_merger_list\.\d+)\.linear_fc[12]'
           r'|.*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)')


def load(p):
    return json.loads(pathlib.Path(p).read_text(encoding='utf-8'))


FOLD_DIRS = {False: 'runs/research_20261203/vlm_aug_folds', True: 'runs/research_20261203/vlm_aug_folds_syn'}


def out_error(root, out, synth):
    """回傳錯誤訊息或 None：合成臂只能寫進 vlm_aug_folds_syn 的新子目錄，非合成臂只能寫進 vlm_aug_folds 的新子目錄。"""
    want = (pathlib.Path(root)/FOLD_DIRS[bool(synth)]).resolve()
    if want not in pathlib.Path(out).resolve().parents:
        return f'擴增比較的結果須另存在 {FOLD_DIRS[bool(synth)]} 的新子目錄（--synth {"有" if synth else "無"}）'
    return None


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


LUT_JSON = ('data/derived/ironbow_lut.json', 'b79119c258cd07478c7a76df2bd3c63ae7f70141b7e0e8b93b0e96ed96ebc765')
LUT_TABLE = ('data/derived/ironbow_lut_rgb2idx_v2.npy', '5e5b9f1059b402a17db56e260ad136aa4cc3e97f28b4d31805cf4f6e1c4f37d0')
T_RANGE, SIGMA_MAX, INSET_MAX = (42., 52.), .9, .04
EVAL_PRM = dict(T=47., sigma=.45, inset=.03)


def colourful(x):
    """綠框只占細線；真的偽彩色圖大多數像素三通道不同。"""
    return float((x[..., 0] != x[..., 1]).mean()) > .2


def aug_params(seed, ep, iid, p):
    r = random.Random(f'seg0aug|{seed}|train:{ep}|{iid}')
    if r.random() >= p: return None
    return dict(T=r.uniform(*T_RANGE), sigma=r.uniform(0., SIGMA_MAX), inset=r.uniform(0., INSET_MAX))


def render_seg0(gray, objs, idx, prm, lut, render, colour):
    sides = [math.sqrt(max(1., abs(cv2.contourArea(np.asarray(o['points'], np.float32))))) for o in objs if len(o['points']) >= 3]
    s = min(1., prm['T'] / float(np.median(sides)))
    g1 = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1. else gray
    if prm['sigma'] > .05: g1 = cv2.GaussianBlur(g1, (0, 0), prm['sigma'])
    col = render(g1, lut.palette, 95, 4)
    img = col if colour else cv2.cvtColor(lut.to_gray(col), cv2.COLOR_GRAY2BGR)
    q = np.asarray(objs[idx]['points'], np.float32) * s; m = q.mean(0); q = m + (q - m) * (1. - prm['inset'])
    return crop(img, q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--aug', choices=('none', 'gray', 'colour'), default='none'); ap.add_argument('--aug-p', type=float, default=.5)
    ap.add_argument('--synth', default='', help='VLM 合成熱點資料夾（vlm_synth_2f.py 的輸出；含 manifest.json 與 frames/）')
    ap.add_argument('--synth-frac', type=float, default=.5, help='每輪加入的合成「對」數＝此比例×真熱點數（每對一正一負）')
    ap.add_argument('--out', help='訓練結果的新資料夾；--check-batch 不寫結果，不帶此項')
    ap.add_argument('--question', choices=('heat', 'direct', 'examples'), default='heat',
                    help='heat：原登記的局部較熱問法；direct／examples：直接問官方熱點，不附／附官方正負範例')
    ap.add_argument('--check-batch', action='store_true', help='僅在 CPU 走正式組批路徑，和逐題處理的輸入比對；不載入模型或打分')
    ap.add_argument('--code', required=True, help='含 spkit（要有 vlm_hardneg）的 src 目錄（例如 code_releases/vlmhn-5bd76ec/src）')
    ap.add_argument('--split-json', required=True, help='{影格: 折}（tools/make_split_gray4.py）')
    ap.add_argument('--fold', type=int, required=True, help='留出折；0＝全部訓練、沒有留出')
    ap.add_argument('--pos-balance', default='none', choices=('none', 'entity'))
    ap.add_argument('--entity-json', default='', help='正例實體平分或 --question examples 需提供實體表（鍵＝影格|GT 編號）')
    ap.add_argument('--epochs', type=int, default=3); ap.add_argument('--neg-per-pos', type=float, help='每輪負例比；heat 預設 3，官方分類兩種題型預設 6')
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--micro', type=int, default=4); ap.add_argument('--accum', type=int, default=4)
    ap.add_argument('--r', type=int, default=16); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--batch-infer', type=int, default=16)
    ap.add_argument('--max-steps', type=int, default=0); ap.add_argument('--eval-limit', type=int, default=0)
    ap.add_argument('--test-gray', action='store_true', help='另對測試集灰階影格上 v5c 偵測框的每一片打分')
    a = ap.parse_args()
    if a.question != 'examples' or not (0. <= a.aug_p <= 1.) or a.test_gray:
        ap.error('擴增比較版只做 --question examples 的四折留出，不讀測試灰階')
    if a.neg_per_pos is None:
        a.neg_per_pos = 3.0 if a.question == 'heat' else 6.0
    if min(a.epochs, a.micro, a.accum, a.batch_infer) < 1 or min(a.max_steps, a.eval_limit) < 0 or not (a.neg_per_pos > 0):
        ap.error('輪數與批次需為正整數、負例比需為正數，步數／評分筆數限制不可為負')
    if (a.check_batch or a.question != 'heat') and (a.fold not in (1, 2, 3, 4) or a.test_gray):
        ap.error('輸入驗收及新問法只使用官方訓練資料四折，不讀測試灰階')
    if a.check_batch:
        if a.out or a.max_steps or a.eval_limit:
            ap.error('--check-batch 不收 --out、--max-steps 或 --eval-limit')
        os.environ['CUDA_VISIBLE_DEVICES'] = ''; cv2.setNumThreads(1)
        out = None
    else:
        if not a.out:
            ap.error('訓練需指定 --out')
        out = (ROOT/a.out).resolve()
        err = out_error(ROOT, out, a.synth)
        if err:
            ap.error(err)
        if out.exists():
            raise SystemExit(f'refusing to overwrite {out}')
    sys.path.insert(1, str(pathlib.Path(a.code)))
    random.seed(a.seed); np.random.seed(a.seed)
    from spkit.data.ironbow import is_colored
    from spkit.data.labelme import load_train_gt
    from spkit.vlm_hardneg import balanced_positive_sample, epoch_samples
    from spkit.data.ironbow import IronbowLUT, render_he_pseudocolor
    import hashlib as _h
    import inspect as _inspect
    for rel, digest in (LUT_JSON, LUT_TABLE):
        if _h.sha256((ROOT/rel).read_bytes()).hexdigest() != digest:
            raise SystemExit('Ironbow 查表檔指紋不符：' + rel)
    lut = IronbowLUT.load(str(ROOT/LUT_JSON[0]), fast=True)
    render_sha = _h.sha256(_inspect.getsource(render_he_pseudocolor).encode()).hexdigest()
    rendered = collections.Counter()
    train_root = ROOT/'data/train/9_16_train_set/train'
    test_root = ROOT/'data/test/9_30_test_set'
    raw_split = load(a.split_json)
    if a.question != 'heat' and (any(type(f) is not int for f in raw_split.values()) or set(raw_split.values()) != {1,2,3,4}):
        raise SystemExit('官方分類需用完整的整數四折分折檔，不改寫折號')
    split = {str(k): int(v) for k, v in raw_split.items()}
    gt = load_train_gt(str(train_root), modalities=('IR',))
    missing = sorted(k for k in gt if pathlib.Path(k).stem not in split)
    if missing:
        raise SystemExit(f'{len(missing)} training frames missing from the split, e.g. {missing[:3]}')
    folds = sorted(set(split.values()))
    if a.fold != 0 and a.fold not in folds:
        raise SystemExit(f'fold {a.fold} not in {folds}')
    is_train = lambda k: a.fold == 0 or split[pathlib.Path(k).stem] != a.fold  # noqa: E731
    items = {f'{k}|{j}': (k, j, o['label'] == 'hotspot') for k in sorted(gt) for j, o in enumerate(gt[k])
             if len(o['points']) >= 3 and o['label'] in ('hotspot', 'solar_panel')}
    pos = sorted(i for i, (k, j, h) in items.items() if h and is_train(k))
    pool = sorted(i for i, (k, j, h) in items.items() if not h and is_train(k))
    held = sorted(i for i, (k, j, h) in items.items() if not is_train(k))
    if a.eval_limit:
        held = held[:a.eval_limit]
    if not pos:
        raise SystemExit('no training positives')
    n_neg = int(round(a.neg_per_pos * len(pos)))
    ent_of = None; ent_map = None
    if a.pos_balance == 'entity' or a.question == 'examples':
        if not a.entity_json:
            raise SystemExit('實體平分與官方範例題都需 --entity-json')
        ent_map = load(a.entity_json)
    if a.pos_balance == 'entity':
        ent_of = {}
        for i in pos:
            k, j, _ = items[i]
            e = ent_map.get(f'{pathlib.Path(k).stem}|{j}')
            if e is not None:
                ent_of[i] = e
        if len(ent_of) != len(pos):
            raise SystemExit(f'{len(pos) - len(ent_of)} positives have no entity in {a.entity_json}')
    bank = None; prompt = GRAY_PROMPT
    if a.question != 'heat':
        rel = pathlib.Path(__file__).resolve().parent
        if not all((rel/n).is_file() for n in ('gray_label_packet.py','gray_label_refs.py')):
            raise SystemExit('新題型的兩個輸入模組必須和訓練程式出自同一份快照')
        sys.path.insert(0, str(rel))
        from gray_label_packet import QUESTION, make_batch
        from gray_label_refs import build_bank
        prompt = QUESTION
        if a.question == 'examples':
            from spkit.data.splits import load_groups
            groups = load_groups(str(ROOT/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
            bank = build_bank({k: v for k,v in gt.items() if is_train(k)}, groups, split, ent_map, a.fold)
    det = load(ROOT/'runs/submit/v5c/det_ir.json')['pred'] if a.test_gray else {}
    test_keys = []
    for key in sorted(det):
        im = cv2.imread(str(test_root/key), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(key)
        if not is_colored(im):
            test_keys += [f'{key}|{i}' for i, o in enumerate(det[key]) if len(o['points']) >= 3]
    setup = {'fold': a.fold, 'pos_balance': a.pos_balance, 'pos_entities': len(set(ent_of.values())) if ent_of else None,
             'train_pos': len(pos), 'neg_pool': len(pool), 'n_neg_per_epoch': n_neg, 'held': len(held),
             'held_hot': sum(1 for i in held if items[i][2]), 'test_gray': len(test_keys),
             'held_frames_by_fold': dict(collections.Counter(split[pathlib.Path(items[i][0]).stem] for i in held))}
    # 合成列：鍵＝來源訓練圖｜100000＋列號（組題函式只依影格抽不同航次的範例；不需要 GT 物件）
    synth = {}
    if a.synth:
        sd = pathlib.Path(a.synth); sman = load(sd/'manifest.json')['rows']
        for r0 in sman:
            if not is_train(r0['source']):
                continue  # 來源影格在留出折：不用（避免留出洩漏）
            synth[f'{r0["source"]}|{100000 + int(r0["row"])}'] = r0
        if not synth: raise SystemExit('no usable synthetic rows')
    s_pos = sorted(k for k, r0 in synth.items() if r0['label'] == 'hotspot'); s_pair = {}
    for k, r0 in synth.items(): s_pair.setdefault(r0['pair'], []).append(k)
    pairs_ok = sorted(p for p, ks in s_pair.items() if len(ks) == 2)
    n_syn = int(round(a.synth_frac * len(pos))) if synth else 0
    setup['synth'] = {'dir': a.synth or None, 'rows_usable': len(synth), 'pairs_usable': len(pairs_ok), 'pairs_per_epoch': n_syn,
                      'flights': sorted({r0['flight'] for r0 in synth.values()}) if synth else []}

    def label_of(iid):
        return int(synth[iid]['label'] == 'hotspot') if iid in synth else int(items[iid][2])

    def frame_of(iid):
        return synth[iid]['source'] if iid in synth else items[iid][0]

    def epoch_batches(ep):
        r = random.Random(a.seed * 1000 + ep)
        pos_ep = balanced_positive_sample(pos, ent_of, len(pos), random.Random(a.seed * 1000 + ep + 777)) if ent_of else pos
        samp = epoch_samples(pos_ep, pool, set(), n_neg, 'ctrl', 1.0, r)
        if n_syn:  # 每輪固定種子抽 n_syn 對合成（一正一負同影格），權重 1
            rs = random.Random(f'synth|{a.seed}|{ep}')
            for p in rs.sample(pairs_ok, min(n_syn, len(pairs_ok))):
                samp += [(k, label_of(k), 1.0) for k in sorted(s_pair[p])]
        by_frame = collections.defaultdict(list)
        for iid, y, w in samp:
            by_frame[iid.rsplit('|', 1)[0]].append((iid, y, w))
        fr = sorted(by_frame); r.shuffle(fr)
        seq = []
        for k in fr:
            xs = by_frame[k]; r.shuffle(xs); seq += xs
        return [seq[s:s + a.micro] for s in range(0, len(seq), a.micro)]

    schedules = [epoch_batches(e) for e in range(a.epochs)]
    per_epoch = [len(m) for m in schedules]
    full_steps = sum(math.ceil(n / a.accum) for n in per_epoch)
    # 舊問法的預設步數保持原登記；兩個新臂都逐輪結清尾批。
    planned_steps = math.ceil(sum(per_epoch) / a.accum) if a.question == 'heat' else full_steps
    total = min(planned_steps, a.max_steps) if a.max_steps else planned_steps
    import hashlib
    schedule_hash = hashlib.sha256()
    for ep, batches in enumerate(schedules):
        flip = random.Random(a.seed * 7919 + ep)
        for mb in batches:
            if any(not is_train(frame_of(k)) or label_of(k) != y for k,y,_ in mb):
                raise ValueError('待判題排程含留出資料或錯誤官方標籤')
            schedule_hash.update(json.dumps([ep,[(k,y,w,flip.random()<.5) for k,y,w in mb]],separators=(',',':')).encode()+b'\n')
    setup.update(epoch_microbatches=per_epoch, step_budget='legacy' if a.question=='heat' else 'per_epoch',
                 planned_steps=planned_steps, full_target_plan_sha256=schedule_hash.hexdigest())
    setup['question'] = a.question
    setup['reference_policy'] = 'gray-label-v1' if bank is not None else None
    setup['reference_sources'] = bank.counts() if bank is not None else None
    print('[setup]', json.dumps(setup, ensure_ascii=False), flush=True)

    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoProcessor
    if a.check_batch:
        torch.set_num_threads(1)
    else:
        torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV, local_files_only=True)
    proc.tokenizer.padding_side = 'left'
    yes = proc.tokenizer.encode('是', add_special_tokens=False); no = proc.tokenizer.encode('否', add_special_tokens=False)
    if len(yes) != 1 or len(no) != 1:
        raise SystemExit('yes/no must each be a single token')

    @functools.lru_cache(maxsize=64)
    def train_frame(key):
        g = cv2.imread(str(train_root/'IR'/'image'/pathlib.Path(key).name), cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise FileNotFoundError(key)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

    @functools.lru_cache(maxsize=64)
    def test_frame(key):
        im = cv2.imread(str(test_root/key), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(key)
        return cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)

    def item_crop(iid):
        k, j = iid.rsplit('|', 1)
        return crop(train_frame(k), np.array(gt[k][int(j)]['points'], np.float32))

    def test_crop(tk):
        k, i = tk.rsplit('|', 1)
        return crop(test_frame(k), np.array(det[k][int(i)]['points'], np.float32))

    @functools.lru_cache(maxsize=32)
    def ref_image(ref):
        return item_crop(f'{ref[0]}|{ref[1]}')

    @functools.lru_cache(maxsize=16)
    def synth_frame(path, colour):
        g = cv2.imread(str(pathlib.Path(a.synth)/path), cv2.IMREAD_GRAYSCALE)
        if g is None: raise FileNotFoundError(path)
        return lut.colorize(g, jpeg_quality=95, sampling='444', chroma_down=4) if colour else cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

    def synth_crop(iid, ep):
        r0 = synth[iid]; ins = random.Random(f'synthinset|{a.seed}|{ep}|{iid}').uniform(0., INSET_MAX)
        q = np.asarray(r0['quad'], np.float32); m = q.mean(0); q = m + (q - m) * (1. - ins)
        return crop(synth_frame(r0['frame'], a.aug == 'colour'), q)

    def train_queries(mb, flip, ep=0, use_aug=True):
        keys, ims, ys, weights = [], [], [], []
        for iid, y, w in mb:
            if y not in (0, 1) or y != label_of(iid) or not is_train(frame_of(iid)):
                raise ValueError('訓練目標和官方訓練側標註不符')
            if iid in synth:
                rendered['synth'] += 1
                im = synth_crop(iid, ep)
                keys.append(iid); ims.append(im[:, ::-1].copy() if flip.random() < 0.5 else im)
                ys.append(float(y)); weights.append(float(w)); continue
            prm = aug_params(a.seed, ep, iid, a.aug_p) if (use_aug and a.aug != 'none') else None
            if prm is None:
                im = item_crop(iid)
            else:
                k, j = iid.rsplit('|', 1); rendered[ep] += 1
                im = render_seg0(np.ascontiguousarray(train_frame(k)[:, :, 0]), gt[k], int(j), prm, lut, render_he_pseudocolor, a.aug == 'colour')
            keys.append(iid); ims.append(im[:, ::-1].copy() if flip.random() < 0.5 else im)
            ys.append(float(y)); weights.append(float(w))
        return keys, ims, ys, weights

    @functools.lru_cache(maxsize=4)
    def seg0_eval_frame(key, colour):
        gray = np.ascontiguousarray(train_frame(key)[:, :, 0])
        sides = [math.sqrt(max(1., abs(cv2.contourArea(np.asarray(o['points'], np.float32))))) for o in gt[key] if len(o['points']) >= 3]
        s = min(1., EVAL_PRM['T'] / float(np.median(sides)))
        g1 = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1. else gray
        g1 = cv2.GaussianBlur(g1, (0, 0), EVAL_PRM['sigma'])
        col = render_he_pseudocolor(g1, lut.palette, 95, 4)
        return (col if colour else cv2.cvtColor(lut.to_gray(col), cv2.COLOR_GRAY2BGR)), s

    def seg0_eval_crop(iid, colour):
        k, j = iid.rsplit('|', 1); img, s = seg0_eval_frame(k, colour)
        q = np.asarray(gt[k][int(j)]['points'], np.float32) * s; m = q.mean(0); q = m + (q - m) * (1. - EVAL_PRM['inset'])
        return crop(img, q)

    def cpu_inputs(ims_bgr, keys, phase):
        if not keys or len(ims_bgr) != len(keys):
            raise ValueError('每個待判鍵必須精確對應一張輸入圖')
        if a.question == 'heat':
            flat = ims_bgr
            msgs = [[{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': GRAY_PROMPT}]}] for _ in keys]
            orders = [[(k.rsplit('|',1)[0], int(k.rsplit('|',1)[1]))] for k in keys]
        else:
            msgs, flat, orders = make_batch(a.question, keys, ims_bgr, split=split, fold=a.fold, seed=a.seed, phase=phase, bank=bank, ref_image=ref_image)
        images = [Image.fromarray(cv2.cvtColor(x, cv2.COLOR_BGR2RGB)) for x in flat]
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        batch = proc(text=texts, images=images, return_tensors='pt', padding=True)
        if batch['input_ids'].shape[0] != len(keys) or len(batch['image_grid_thw']) != len(flat) or not batch['attention_mask'][:, -1].all():
            raise ValueError('處理後的題數、圖數或末 token 位置不符')
        return batch, orders

    def zscore(model, ims_bgr, keys, phase):
        batch, _ = cpu_inputs(ims_bgr, keys, phase)
        lg = model(**{k: v.cuda() for k, v in batch.items()}, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        if lg.shape[0] != len(keys): raise ValueError('每題應恰有一個輸出')
        return lg[:, yes[0]] - lg[:, no[0]]

    def score(model, crops_fn, keys, adapter=True, tag=''):
        model.eval(); zs = []; t0 = time.time()
        with torch.inference_mode():
            for s in range(0, len(keys), a.batch_infer):
                sub = keys[s:s + a.batch_infer]
                ims = [crops_fn(x) for x in sub]; phase = 'held' if tag.startswith('held') else 'probe'  # 三種渲染用同一組示範
                if adapter:
                    vals = zscore(model, ims, sub, phase).cpu()
                else:
                    with model.disable_adapter():
                        vals = zscore(model, ims, sub, phase).cpu()
                if not torch.isfinite(vals).all(): raise ValueError('推論分數不是有限數')
                zs += vals.tolist()
                if tag and (s // a.batch_infer) % 250 == 0:
                    print(f'[score {tag}] {s + len(ims)}/{len(keys)} {time.time() - t0:.0f}s', flush=True)
        return [float(v) for v in zs]

    if a.check_batch:
        # 訓練與打分用相同的 cpu_inputs。正、負訓練題使本檢查能核對損失標籤；答案沒有傳入組題器。
        tk, ti, ty, tw = train_queries([(pos[0],1,1.),(pool[0],0,1.)], random.Random(1), use_aug=False)
        if a.aug != 'none':  # 擴增渲染：固定種子可重現、和原灰階不同、彩色與否符合臂別
            rows = [i for i in pos[:400] if aug_params(a.seed, 0, i, a.aug_p) is not None][:2]
            for i in rows:
                k, j = i.rsplit('|', 1); prm = aug_params(a.seed, 0, i, a.aug_p)
                x1 = render_seg0(np.ascontiguousarray(train_frame(k)[:, :, 0]), gt[k], int(j), prm, lut, render_he_pseudocolor, a.aug == 'colour')
                x2 = render_seg0(cv2.imread(str(train_root/'IR'/'image'/pathlib.Path(k).name), cv2.IMREAD_GRAYSCALE), gt[k], int(j), prm, lut, render_he_pseudocolor, a.aug == 'colour')
                is_col = colourful(x1)
                if not np.array_equal(x1, x2) or x1.shape != (448, 448, 3) or np.array_equal(x1, item_crop(i)) or is_col != (a.aug == 'colour'):
                    raise ValueError('擴增渲染不可重現、與原圖相同，或彩色與否不符')
            for i in held[:2]:
                for colour in (True, False):
                    x = seg0_eval_crop(i, colour)
                    if x.shape != (448, 448, 3) or colourful(x) != colour: raise ValueError('留出段 0 式渲染不符')
            print(f'[aug-check] arm={a.aug} rendered_rows={len(rows)} render_sha256={render_sha}', flush=True)
        if synth:  # 合成列：組題接受、範例來自不同航次、彩色與否符合臂別、正負各一
            groups_s = {r0['source']: r0['flight'] for r0 in synth.values()}
            for k in (s_pos[0], next(x for x in sorted(synth) if synth[x]['label'] != 'hotspot')):
                x = synth_crop(k, 0); batch1, lay1 = cpu_inputs([x], [k], 'train:0')
                ref_frames = {pathlib.Path(r[0]).stem for r in lay1[0][:-1]}
                if x.shape != (448, 448, 3) or colourful(x) != (a.aug == 'colour') or lay1[0][-1] != (synth[k]['source'], int(k.rsplit('|', 1)[1])):
                    raise ValueError('合成列渲染或組題不符')
                print(f'[synth-check] key={k} label={synth[k]["label"]} source_flight={groups_s[synth[k]["source"]]} ref_frames={sorted(ref_frames)}', flush=True)
        if ty != [1.,0.] or tw != [1.,1.] or not np.array_equal(ti[0],item_crop(tk[0])[:,::-1]) or not np.array_equal(ti[1],item_crop(tk[1])):
            raise ValueError('訓練題目、翻轉或損失目標錯位')
        hk = [held[0], next(k for k in held if items[k][0] != items[held[0]][0])]
        for phase, keys, ims in [('train:0',tk,ti),('held',hk,[item_crop(i) for i in hk])]:
            together, layouts = cpu_inputs(ims, keys, phase); gi = pi = 0
            if np.array_equal(ims[0],ims[1]): raise ValueError('兩題圖相同，不能驗證跨列錯位')
            for row, iid in enumerate(keys):
                one, lay = cpu_inputs([ims[row]], [iid], phase)
                if lay[0] != layouts[row] or f'{lay[0][-1][0]}|{lay[0][-1][1]}' != iid: raise ValueError('示範隨分批改變或待判鍵錯位')
                ids = together['input_ids'][row][together['attention_mask'][row].bool()]
                if not torch.equal(ids,one['input_ids'][0][one['attention_mask'][0].bool()]): raise ValueError('批次與單題文字 token 不同')
                fields = proc.tokenizer.decode(ids.tolist(), skip_special_tokens=False, clean_up_tokenization_spaces=False)
                import re
                fields = re.sub(r'(?:<\|image_pad\|>)+', '<|image_pad|>', fields).split('<|image_pad|>')
                if len(fields) != len(lay[0])+1 or prompt not in fields[-1]: raise ValueError('圖片 token 與問題的分列不符')
                if bank is not None:
                    from gray_label_packet import CLASS_NAME
                    for j, ref in enumerate(lay[0][:-1],1):
                        if f'標註為「{CLASS_NAME[bank.labels[ref]]}」' not in fields[j]: raise ValueError('批次示範的圖文錯位')
                grids = one['image_grid_thw']; nimg = len(grids); npix = len(one['pixel_values'])
                if not torch.equal(together['image_grid_thw'][gi:gi+nimg],grids) or not torch.equal(together['pixel_values'][pi:pi+npix],one['pixel_values']):
                    raise ValueError('批次與逐題的視覺張量不同')
                for j, (ref, grid) in enumerate(zip(lay[0],grids,strict=True)):
                    individual = ims[row] if j==nimg-1 else item_crop(f'{ref[0]}|{ref[1]}')
                    pil = Image.fromarray(cv2.cvtColor(individual,cv2.COLOR_BGR2RGB))
                    expected = proc.image_processor(images=[pil],return_tensors='pt')['pixel_values']
                    n = int(grid.prod()); actual = together['pixel_values'][pi:pi+n]
                    if not torch.equal(actual,expected): raise ValueError('批次圖像和獨立讀取該物件的圖像不同')
                    pi += n
                gi += nimg
            if gi != len(together['image_grid_thw']) or pi != len(together['pixel_values']) or torch.cuda.is_initialized():
                raise ValueError('未完整消耗批次影像，或非 CPU 檢查')
            h = hashlib.sha256(json.dumps([keys,ty,tw] if phase=='train:0' else keys).encode())
            for im in ims: h.update(im.tobytes())
            print(f'[batch-check] fold={a.fold} mode={a.question} phase={phase} rows={len(keys)} images={gi} target_sha256={h.hexdigest()} singles_match=True cuda=False',flush=True)
        return

    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3VLForConditionalGeneration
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

    # 渲染與提示詞的基本檢查：不掛 adapter，對訓練折 32 個熱點與 32 個正常各打一次，印平均 z（只記錄、不當關卡）
    rng0 = random.Random(a.seed + 99)
    chk_p = rng0.sample(pos, min(32, len(pos))); chk_n = rng0.sample(pool, min(32, len(pool)))
    zp = score(model, item_crop, sorted(chk_p), adapter=False); zn = score(model, item_crop, sorted(chk_n), adapter=False)
    zero_shot_check = {'hot_mean': float(np.mean(zp)), 'normal_mean': float(np.mean(zn)), 'n': [len(zp), len(zn)]}
    print('[zero-shot check]', json.dumps(zero_shot_check), flush=True)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); model.enable_input_require_grads()

    warm = max(1, int(total * 0.05))
    opt = torch.optim.AdamW([p for _, p in trainable], lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.1, 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1)))))
    torch.cuda.reset_peak_memory_stats(); step = 0; t0 = time.time(); losses = []; logs = []
    model.train()
    for ep, mbs in enumerate(schedules):
        flip = random.Random(a.seed * 7919 + ep)
        for s in range(0, len(mbs), a.accum):
            opt.zero_grad(set_to_none=True)
            group = mbs[s:s + a.accum]
            for mb in group:
                keys, ims, labels, weights = train_queries(mb, flip, ep)
                y = torch.tensor(labels, device='cuda'); wt = torch.tensor(weights, device='cuda')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    z = zscore(model, ims, keys, f'train:{ep}')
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
    if step != total or (a.question != 'heat' and not a.max_steps and step != full_steps):
        raise RuntimeError(f'更新次數不符：實際 {step}，預定 {total}，完整逐輪 {full_steps}')
    t1 = time.time()
    z_held = score(model, item_crop, held, tag='held') if held else []
    z_c = score(model, lambda i: seg0_eval_crop(i, True), held, tag='held_seg0c') if held else []
    z_g = score(model, lambda i: seg0_eval_crop(i, False), held, tag='held_seg0g') if held else []
    z_test = score(model, test_crop, test_keys, tag='test_gray') if test_keys else None
    print(f'[eval] held={len(held)} test_gray={len(test_keys)} {time.time() - t1:.0f}s', flush=True)
    out.mkdir(parents=True)
    res = {'args': vars(a), 'setup': setup, 'targets': TARGETS, 'model': MODEL, 'revision': REV, 'prompt': prompt,
           'zero_shot_check': zero_shot_check, 'train_seconds': round(train_s), 'eval_seconds': round(time.time() - t1),
           'steps': step, 'logs': logs, 'peak_gib': round(torch.cuda.max_memory_allocated() / 2**30, 2),
           'held': [[i, int(items[i][2]), z] for i, z in zip(held, z_held)],
           'held_seg0c': [[i, int(items[i][2]), z] for i, z in zip(held, z_c)],
           'held_seg0g': [[i, int(items[i][2]), z] for i, z in zip(held, z_g)],
           'aug': {'arm': a.aug, 'p': a.aug_p, 'T': T_RANGE, 'sigma_max': SIGMA_MAX, 'inset_max': INSET_MAX, 'eval': EVAL_PRM,
                   'rendered_by_epoch': dict(rendered), 'render_sha256': render_sha, 'lut': [LUT_JSON[1], LUT_TABLE[1]], 'synth': setup.get('synth')},
           'free_gb_after': round(shutil.disk_usage(str(ROOT)).free / 1e9, 3)}
    if z_test is not None:
        res['test_gray'] = {k: z for k, z in zip(test_keys, z_test)}
    (out/'result.json').write_text(json.dumps(res, ensure_ascii=False), encoding='utf-8')
    print(f'[done] steps={step} train={train_s:.0f}s held={len(held)} test_gray={len(test_keys)}', flush=True)


if __name__ == '__main__':
    main()
