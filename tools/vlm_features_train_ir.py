"""訓練集 IR 模組的 VLM 特徵（只做推論）：灰階影像依測試偽彩色的分布上色後，用和段 0 完全相同的切圖與提示詞。

在 5090 上以檔案執行：<ROOT>\\envs\\py311\\python.exe -B -X utf8 <本檔> --out runs/vlm_feat_train_ir_r1 [--limit 32]
- 上色：每張影像先依 ironbow.stretch_for_palette(mode='quantile') 對齊測試偽彩色的亮度分布，再用色盤上色並以 JPEG 90 壓縮
  （同 build_crops 的 simulate_mode=quantile）。
- 樣本：全部熱點模組，加上依群分層抽樣的正常模組（--normals 片）。標註只用於之後訓練判斷頭，段 0 的 9 群完全不參與訓練，
  留作檢驗。
- 每片存的特徵與 vlm_features_seg0.py 相同：最後一個字元在 LAYERS 層、影像字元在 IMG_LAYER 層的隱藏狀態，以及零樣本「是」機率。
- 輸出（不覆寫）：<out>/index.json（[影格, 物件序, 標籤, 群]）、last_L{層}.npy、img_L{層}.npy、p_yes.npy、summary.json。
"""
import argparse
import collections
import json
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
LAYERS = (12, 18, 24, 30, 36)
IMG_LAYER = 18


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
    ap.add_argument('--out', default='runs/vlm_feat_train_ir_r1')
    ap.add_argument('--normals', type=int, default=4000)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--limit', type=int, default=0)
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
    rng = random.Random(0)
    hot, normal_by_g = [], collections.defaultdict(list)
    for k, objs in gt.items():
        fr = pathlib.Path(k).stem; g = groups.get(fr, '?')
        for j, o in enumerate(objs):
            if len(o['points']) < 3:
                continue
            (hot if o['label'] == 'hotspot' else normal_by_g[g]).append((k, j, o['label'], g))
    n_groups = len(normal_by_g); normals = []
    for g, lst in sorted(normal_by_g.items()):
        rng.shuffle(lst); normals += lst[:max(1, a.normals // n_groups)]
    items = sorted(hot + normals, key=lambda x: (x[0], x[1]))
    if a.limit:
        items = items[:a.limit]
    print(f'[setup] hotspots={len(hot)} normals={len(normals)} items={len(items)} groups={dict(collections.Counter(x[3] for x in items))}', flush=True)

    import functools
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    lut = IronbowLUT.load(str(ROOT/'data/derived/ironbow_lut.json'))
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV, local_files_only=True)
    proc.tokenizer.padding_side = 'left'
    yes = proc.tokenizer.encode('是', add_special_tokens=False); no = proc.tokenizer.encode('否', add_special_tokens=False)
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, revision=REV, local_files_only=True, dtype=torch.bfloat16,
                                                            attn_implementation='sdpa').cuda().eval()
    img_tok = model.config.image_token_id

    @functools.lru_cache(maxsize=32)
    def colored(key):
        g0 = cv2.imread(str(train_root/'IR'/'image'/pathlib.Path(key).name), cv2.IMREAD_GRAYSCALE)
        if g0 is None:
            raise FileNotFoundError(key)
        return lut.colorize(stretch_for_palette(g0, 0.009, mode='quantile'), 90)

    def encode(batch):
        ims = [Image.fromarray(cv2.cvtColor(crop(colored(k), gt[k][j]['points']), cv2.COLOR_BGR2RGB)) for k, j, _, _ in batch]
        msgs = [[{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PC_PROMPT}]}] for _ in ims]
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        return {k: v.cuda() for k, v in proc(text=texts, images=ims, return_tensors='pt', padding=True).items()}

    N, D = len(items), model.config.text_config.hidden_size
    last = {L: np.zeros((N, D), np.float16) for L in LAYERS}
    imgf = np.zeros((N, D), np.float16); p_yes = np.zeros(N, np.float32)
    t0 = time.time()
    with torch.inference_mode():
        for s in range(0, N, a.batch):
            b = items[s:s + a.batch]
            enc = encode(b)
            o = model(**enc, use_cache=False, output_hidden_states=True, logits_to_keep=1)
            for L in LAYERS:
                v = o.hidden_states[L][:, -1, :].float()
                if not torch.isfinite(v).all():
                    raise SystemExit(f'nonfinite hidden state at layer {L}, batch {s}')
                last[L][s:s + len(b)] = v.cpu().numpy().astype(np.float16)
            m = (enc['input_ids'] == img_tok).unsqueeze(-1).float()
            imgf[s:s + len(b)] = ((o.hidden_states[IMG_LAYER].float() * m).sum(1) / m.sum(1)).cpu().numpy().astype(np.float16)
            p_yes[s:s + len(b)] = o.logits[:, -1, :].float()[:, [yes[0], no[0]]].softmax(-1)[:, 0].cpu().numpy()
            if s == 0 or (s // a.batch) % 50 == 0:
                print(f'[{s + len(b)}/{N}] {time.time() - t0:.0f}s peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GB', flush=True)
    labels = np.array([x[2] == 'hotspot' for x in items])
    auc = None
    if labels.any() and (~labels).any():
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(labels, p_yes))
    out.mkdir(parents=True)
    for L in LAYERS:
        np.save(out/f'last_L{L}.npy', last[L])
    np.save(out/f'img_L{IMG_LAYER}.npy', imgf); np.save(out/'p_yes.npy', p_yes)
    (out/'index.json').write_text(json.dumps([list(x) for x in items], ensure_ascii=False), encoding='utf-8')
    (out/'summary.json').write_text(json.dumps({'args': vars(a), 'items': N, 'hotspots': int(labels.sum()), 'zero_shot_auc': auc,
                                                'seconds': round(time.time() - t0, 1), 'layers': LAYERS, 'img_layer': IMG_LAYER,
                                                'model': MODEL, 'revision': REV, 'prompt': PC_PROMPT}, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'[done] items={N} hotspots={int(labels.sum())} zero_shot_auc={auc} seconds={time.time() - t0:.0f}', flush=True)


if __name__ == '__main__':
    main()
