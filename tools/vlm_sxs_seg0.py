"""段 0 熱點：VLM 並排比較同一片模組的多張照片（11/21 14:06 登記；只做推論，不訓練）。

在 5090 上執行：<ROOT>\\envs\\py311\\python.exe -B -X utf8 tools/vlm_sxs_seg0.py --items <清單> --out <輸出>
- 清單：[{board, part, views: [[測試影像鍵, det 物件編號, 是否旗標], ...]}, ...]（最多 9 張／圖）。
- 每張照片切模組周圍兩倍、224×224、畫綠框、左上角標編號（1 起），排成 3×3（672×672）一張圖；框用 runs/submit/v5c/det_ir.json。
- 對圖內每個旗標問：只看第 i 張，綠框模組的熱點是否清楚明顯；分數＝P(是)/(P(是)+P(否))。
- 模型：Qwen3-VL-32B-Instruct（nf4，視覺編碼器與 lm_head 不量化），和 vlm_grade_seg0.py 相同設定。
- 輸出（不覆寫）：{model, fields, rows: [[影像鍵, 物件, 板子, 格, 編號, p_yes, 是否兩字機率總和], ...], sec}。
只用測試影像與我們自己的偵測框，不讀任何標註。
"""
import argparse
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
os.environ.update(HF_HOME=str(ROOT/'cache/hf'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TORCH_HOME=str(ROOT/'cache/torch'))
for p in (ROOT/'envs/vlm_adapter_libs_0171', ROOT/'envs/vlm_bnb_libs'):
    sys.path.insert(0, str(p))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

MID = 'Qwen/Qwen3-VL-32B-Instruct'
HEAD = ('這張圖把同一片太陽能模組在 {n} 張不同照片裡的樣子排在一起，每一格左上角的數字是照片編號，綠框框住的是那片模組。'
        '這是偽彩色熱影像：白色與黃色最熱，紅色與橘色次之，紫色與黑色最冷。')
ASK = '請只看第 {i} 張：綠框內的模組在那張照片裡，熱點是否清楚明顯？只回答「是」或「否」。'


def crop(img, quad, ctx=2.0, size=224):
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
    cv2.polylines(out, [qq], True, (0, 255, 0), 2)
    return out


def grid(tiles, size=224):
    g = np.zeros((3 * size, 3 * size, 3), np.uint8)
    for j, t in enumerate(tiles):
        r, c = divmod(j, 3)
        g[r * size:(r + 1) * size, c * size:(c + 1) * size] = t
        lab = str(j + 1)
        cv2.putText(g, lab, (c * size + 6, r * size + 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(g, lab, (c * size + 6, r * size + 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', required=True); ap.add_argument('--out', required=True); ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--shuffle-seeds', default='', help='11/21 14:3x：逗號分隔的種子；每個種子把每張拼圖內的張數順序打亂重跑一次（同一次載入），輸出 <out>_s<種子>.json')
    a = ap.parse_args()
    seeds = [int(s) for s in a.shuffle_seeds.split(',') if s.strip()]
    outs = [(None, ROOT/a.out)] if not seeds else [(s, ROOT/a.out.replace('.json', f'_s{s}.json')) for s in seeds]
    for _, o in outs:
        if o.exists():
            raise SystemExit(f'refusing to overwrite {o}')
    import random
    import torch
    from PIL import Image
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    boards = json.loads((ROOT/a.items).read_text(encoding='utf-8'))
    det = json.loads((ROOT/'runs/submit/v5c/det_ir.json').read_text(encoding='utf-8'))['pred']
    proc = AutoProcessor.from_pretrained(MID, local_files_only=True); proc.tokenizer.padding_side = 'left'
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
                           bnb_4bit_use_double_quant=True, llm_int8_skip_modules=['visual', 'lm_head'])
    model = Qwen3VLForConditionalGeneration.from_pretrained(MID, quantization_config=q, device_map={'': 0}, dtype=torch.bfloat16, local_files_only=True).eval()
    tok = proc.tokenizer
    yn = []
    for w in ('是', '否'):
        t = tok.encode(w, add_special_tokens=False)
        if len(t) != 1:
            raise SystemExit(f'token {w!r} is not a single token: {t}')
        yn.append(t[0])
    print(f'loaded {MID}; allocated {torch.cuda.memory_allocated() / 1e9:.1f} GB; boards {len(boards)}', flush=True)
    for seed, out in outs:
        bs = boards
        if seed is not None:
            bs = []
            for b in boards:
                v = list(b['views']); random.Random(seed * 100003 + b['board'] * 101 + b['part']).shuffle(v)
                bs.append({**b, 'views': v})
        run_one(bs, out, seed, proc, model, yn, det, a.batch)


def run_one(boards, out, seed, proc, model, yn, det, batch):
    import torch
    from PIL import Image
    t0 = time.time(); rows = []; queue = []

    def flush():
        ims = [x[0] for x in queue]; prompts = [x[1] for x in queue]
        msgs = [[{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': p}]}] for p in prompts]
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        enc = proc(text=texts, images=ims, return_tensors='pt', padding=True)
        enc = {kk: v.to(model.device) for kk, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()
        pr = logits[:, yn].softmax(1).cpu().numpy(); mass = logits.softmax(1)[:, yn].sum(1).cpu().numpy()
        for (_, _, meta), p, m in zip(queue, pr, mass):
            rows.append(meta + [round(float(p[0]), 5), round(float(m), 4)])
        queue.clear()

    for b in boards:
        tiles = []
        for k, i, _ in b['views']:
            img = cv2.imread(str(ROOT/'data/test/9_30_test_set'/k), cv2.IMREAD_COLOR)
            tiles.append(crop(img, det[k][int(i)]['points']))
        im = Image.fromarray(cv2.cvtColor(grid(tiles), cv2.COLOR_BGR2RGB))
        head = HEAD.format(n=len(tiles))
        for j, (k, i, flagged) in enumerate(b['views']):
            if not flagged:
                continue
            queue.append((im, head + ASK.format(i=j + 1), [k, int(i), b['board'], b['part'], j + 1]))
            if len(queue) == batch:
                flush()
        if len(rows) and len(rows) % 100 < batch:
            print(f'{len(rows)} rows {time.time() - t0:.0f}s', flush=True)
    if queue:
        flush()
    out.write_text(json.dumps({'model': MID, 'shuffle_seed': seed, 'fields': ['key', 'obj', 'board', 'part', 'pos', 'p_yes', 'mass_yn'], 'rows': rows,
                               'sec': round(time.time() - t0)}), encoding='utf-8')
    print(f'done seed={seed} {len(rows)} rows {time.time() - t0:.0f}s; min mass {min(r[6] for r in rows):.3f}', flush=True)


if __name__ == '__main__':
    main()
