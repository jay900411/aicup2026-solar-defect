"""段 0 熱點：把 Qwen3-VL-8B 當特徵抽取器（只做推論，不訓練、不改權重）。

在 5090 上以檔案執行：<ROOT>\\envs\\py311\\python.exe -B -X utf8 <本檔> --out runs/vlm_feat_seg0_r1 [--limit 32]
- 輸入與提示詞和零樣本打分完全相同（原色偽彩色、模組畫綠框、周圍兩倍範圍、448×448、色盤提示）。
- 每片模組存：
    最後一個字元在第 LAYERS 層的隱藏狀態（模型「準備回答」時的完整內部表示，各 4096 維，float16）；
    影像字元在第 IMG_LAYER 層的平均隱藏狀態（4096 維，float16）；
    零樣本的「是」機率（核對用，應與 runs/research_20261109/vlm_ir_full_out.json 一致）。
- 目的：零樣本只取「是／否」兩個字的機率，用到的是內部表示的極小一部分。之後用公開量到的 9 群命中率
  （帶層級比例）在這些特徵上訓練判斷頭，並以「拿掉一群、預測那一群」驗證。
- 輸出（不覆寫）：<out>/index.json、last_L{層}.npy、img_L{層}.npy、p_yes.npy、summary.json。
只用測試影像與我們自己的預測，不讀任何標註。
"""
import argparse
import functools
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
os.environ.update(HF_HOME=str(ROOT/'cache/hf'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TORCH_HOME=str(ROOT/'cache/torch'))
sys.path.insert(0, str(ROOT/'envs/vlm_adapter_libs_0171'))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

MODEL, REV = 'Qwen/Qwen3-VL-8B-Instruct', '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
PC_PROMPT = ('這是一張無人機拍攝的太陽能板陣列偽彩色熱影像的局部：白色與黃色最熱，紅色與橘色次之，紫色與黑色最冷。'
             '綠框框住的是一片太陽能模組。請判斷綠框內的模組是否有比周圍模組明顯更熱的熱點或發熱區域。只回答「是」或「否」。')
LAYERS = (12, 18, 24, 30, 36)
IMG_LAYER = 18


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
    ap.add_argument('--out', default='runs/vlm_feat_seg0_r1')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--limit', type=int, default=0, help='煙霧測試：只處理前幾片模組')
    a = ap.parse_args()
    out = ROOT/a.out
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    det = load(ROOT/'runs/submit/v5c/det_ir.json')['pred']
    fold_of = load(ROOT/'runs/selftrain_seg0_r2/summary.json')['fold_of_frame']
    zs_ref = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']
    items = [(k, i) for k in sorted(fold_of) for i in range(len(det[k]))]
    if a.limit:
        items = items[:a.limit]
    print(f'[setup] modules={len(items)} layers={LAYERS} img_layer={IMG_LAYER}', flush=True)

    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV, local_files_only=True)
    proc.tokenizer.padding_side = 'left'
    yes = proc.tokenizer.encode('是', add_special_tokens=False); no = proc.tokenizer.encode('否', add_special_tokens=False)
    if len(yes) != 1 or len(no) != 1:
        raise SystemExit('yes/no must each be a single token')
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, revision=REV, local_files_only=True, dtype=torch.bfloat16,
                                                            attn_implementation='sdpa').cuda().eval()
    img_tok = model.config.image_token_id
    n_layers = model.config.text_config.num_hidden_layers
    if max(LAYERS) > n_layers or IMG_LAYER > n_layers:
        raise SystemExit(f'model has {n_layers} layers; requested {LAYERS}/{IMG_LAYER}')
    test_root = ROOT/'data/test/9_30_test_set'

    @functools.lru_cache(maxsize=64)
    def image(key):
        im = cv2.imread(str(test_root/key), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(key)
        return im

    def encode(batch):
        ims = [Image.fromarray(cv2.cvtColor(crop(image(k), det[k][i]['points']), cv2.COLOR_BGR2RGB)) for k, i in batch]
        msgs = [[{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PC_PROMPT}]}] for _ in ims]
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        return {k: v.cuda() for k, v in proc(text=texts, images=ims, return_tensors='pt', padding=True).items()}

    N, D = len(items), model.config.text_config.hidden_size
    last = {L: np.zeros((N, D), np.float16) for L in LAYERS}
    imgf = np.zeros((N, D), np.float16)
    p_yes = np.zeros(N, np.float32)
    t0 = time.time()
    with torch.inference_mode():
        for s in range(0, N, a.batch):
            b = items[s:s + a.batch]
            enc = encode(b)
            o = model(**enc, use_cache=False, output_hidden_states=True, logits_to_keep=1)
            hs = o.hidden_states
            for L in LAYERS:
                v = hs[L][:, -1, :].float()
                if not torch.isfinite(v).all():
                    raise SystemExit(f'nonfinite hidden state at layer {L}, batch {s}')
                last[L][s:s + len(b)] = v.cpu().numpy().astype(np.float16)
            m = (enc['input_ids'] == img_tok).unsqueeze(-1).float()
            if (m.sum(1) == 0).any():
                raise SystemExit(f'no image tokens in batch {s}')
            imgf[s:s + len(b)] = ((hs[IMG_LAYER].float() * m).sum(1) / m.sum(1)).cpu().numpy().astype(np.float16)
            p_yes[s:s + len(b)] = o.logits[:, -1, :].float()[:, [yes[0], no[0]]].softmax(-1)[:, 0].cpu().numpy()
            if s == 0 or (s // a.batch) % 50 == 0:
                print(f'[{s + len(b)}/{N}] {time.time() - t0:.0f}s peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GB', flush=True)
    ref = np.array([zs_ref[k][i] for k, i in items], np.float32)
    agree = float(np.corrcoef(ref, p_yes)[0, 1]) if N > 2 else float('nan')
    out.mkdir(parents=True)
    for L in LAYERS:
        np.save(out/f'last_L{L}.npy', last[L])
    np.save(out/f'img_L{IMG_LAYER}.npy', imgf)
    np.save(out/'p_yes.npy', p_yes)
    (out/'index.json').write_text(json.dumps([[k, i] for k, i in items], ensure_ascii=False), encoding='utf-8')
    (out/'summary.json').write_text(json.dumps({'args': vars(a), 'modules': N, 'seconds': round(time.time() - t0, 1),
                                                'zero_shot_corr_with_reference': round(agree, 5), 'max_abs_diff': round(float(np.abs(ref - p_yes).max()), 5),
                                                'layers': LAYERS, 'img_layer': IMG_LAYER, 'model': MODEL, 'revision': REV, 'prompt': PC_PROMPT},
                                               ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'[done] modules={N} corr_with_zero_shot_reference={agree:.5f} seconds={time.time() - t0:.0f}', flush=True)


if __name__ == '__main__':
    main()
