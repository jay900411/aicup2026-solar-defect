"""段 0 熱點：VLM 換問法、換大模型的判讀實驗（只做推論，不訓練）。

在 5090 上執行：<ROOT>\\envs\\py311\\python.exe -B -X utf8 tools/vlm_grade_seg0.py --models 8b,32b --items <清單> --out-dir <資料夾>
- 輸入和現行 8B 分數（runs/research_20261109/vlm_ir_full_out.json）完全相同：原色偽彩色、模組畫綠框、周圍兩倍範圍、448×448、
  色盤提示；框用 runs/submit/v5c/det_ir.json（物件編號＝det 索引）。
- 兩種問法：
  binary：原本的「是／否」提示，分數＝P(是)/(P(是)+P(否))。8B 的這一欄用來核對能重現現行分數。
  graded：請模型依熱點明顯程度給 1–5 分（1＝看不出，5＝非常明顯），取「1」到「5」五個字的機率，算期望分數 E 與 P(4 或 5)。
- 模型：8b＝Qwen3-VL-8B-Instruct（bf16，revision 同現行分數）；32b＝Qwen3-VL-32B-Instruct（nf4，視覺編碼器與 lm_head 不量化）。
  依序載入，中間釋放顯存，不同時佔用 GPU。
- 輸出（不覆寫）：<out-dir>/vlm_grade_<model>.json＝{model, rows: [[影像鍵, 物件, p_yes, E, p45], ...], repro, sec}。
只用測試影像與我們自己的偵測框，不讀任何標註。
"""
import argparse
import gc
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

MODELS = {'8b': ('Qwen/Qwen3-VL-8B-Instruct', '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b', False),
          '32b': ('Qwen/Qwen3-VL-32B-Instruct', None, True)}
HEAD = '這是一張無人機拍攝的太陽能板陣列偽彩色熱影像的局部：白色與黃色最熱，紅色與橘色次之，紫色與黑色最冷。綠框框住的是一片太陽能模組。'
BINARY = HEAD + '請判斷綠框內的模組是否有比周圍模組明顯更熱的熱點或發熱區域。只回答「是」或「否」。'
GRADED = HEAD + ('請評估綠框內的模組上的熱點有多明顯，用 1 到 5 分回答：1＝看不出熱點，2＝可能有一點發熱，3＝有局部發熱但不明顯，'
                 '4＝明顯的熱點，5＝非常明顯的熱點。只回答一個數字。')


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


HEAD_FULL = '這是一張無人機拍攝的太陽能板陣列偽彩色熱影像（整張畫面）：白色與黃色最熱，紅色與橘色次之，紫色與黑色最冷。綠框框住的是其中一片太陽能模組。'
BINARY_FULL = HEAD_FULL + '請看整張畫面，判斷綠框內的模組是否有比畫面中其他模組明顯更熱的熱點或發熱區域。只回答「是」或「否」。'
GRADED_FULL = HEAD_FULL + ('請看整張畫面，評估綠框內的模組上的熱點相對於畫面中其他模組有多明顯，用 1 到 5 分回答：1＝看不出熱點，2＝可能有一點發熱，'
                           '3＝有局部發熱但不明顯，4＝明顯的熱點，5＝非常明顯的熱點。只回答一個數字。')


def full_view(img, quad, color=(0, 255, 0)):
    """整張影格判讀（11/17）：回傳整張影格的副本，只在模組四邊形上畫綠框（線寬 2），原圖不動。標註者看的是整張畫面。"""
    out = img.copy()
    cv2.polylines(out, [np.round(np.asarray(quad, np.float32)).astype(np.int32)], True, color, 2)
    return out


def single_tokens(tok, words):
    ids = []
    for w in words:
        t = tok.encode(w, add_special_tokens=False)
        if len(t) != 1:
            raise SystemExit(f'token {w!r} is not a single token: {t}')
        ids.append(t[0])
    return ids


def load_model(name):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    mid, rev, nf4 = MODELS[name]
    kw = dict(local_files_only=True)
    if rev:
        kw['revision'] = rev
    proc = AutoProcessor.from_pretrained(mid, **kw)
    proc.tokenizer.padding_side = 'left'
    if nf4:
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_use_double_quant=True, llm_int8_skip_modules=['visual', 'lm_head'])
        model = Qwen3VLForConditionalGeneration.from_pretrained(mid, quantization_config=q, device_map={'': 0}, dtype=torch.bfloat16, **kw).eval()
    else:
        model = Qwen3VLForConditionalGeneration.from_pretrained(mid, dtype=torch.bfloat16, attn_implementation='sdpa', **kw).cuda().eval()
    print(f'[{name}] loaded {mid}; allocated {torch.cuda.memory_allocated() / 1e9:.1f} GB', flush=True)
    return proc, model


def run(name, items, det, out_path, batch, view='crop'):
    import torch
    from PIL import Image
    build = full_view if view == 'full' else crop
    p_bin, p_grade = (BINARY_FULL, GRADED_FULL) if view == 'full' else (BINARY, GRADED)
    proc, model = load_model(name)
    tok = proc.tokenizer
    yn = single_tokens(tok, ['是', '否']); digits = single_tokens(tok, ['1', '2', '3', '4', '5'])
    t0 = time.time(); rows = []; skipped = 0
    by_key = {}
    for k, i in items:
        by_key.setdefault(k, []).append(int(i))

    def score(ims, prompt, ids):
        msgs = [[{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]}] for _ in ims]
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        enc = proc(text=texts, images=ims, return_tensors='pt', padding=True)
        enc = {kk: v.to(model.device) for kk, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()
        sub = logits[:, ids]
        return sub.softmax(1).cpu().numpy(), logits.softmax(1)[:, ids].sum(1).cpu().numpy()

    buf = []

    def flush():
        ims = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for _, _, c in buf]
        pb, mass_b = score(ims, p_bin, yn)
        pg, mass_g = score(ims, p_grade, digits)
        for (k, i, _), b, g, mb, mg in zip(buf, pb, pg, mass_b, mass_g):
            e = float(sum((j + 1) * g[j] for j in range(5)))
            rows.append([k, i, round(float(b[0]), 5), round(e, 4), round(float(g[3] + g[4]), 5), round(float(mb), 4), round(float(mg), 4)])
        buf.clear()

    for k in sorted(by_key):
        img = cv2.imread(str(ROOT/'data/test/9_30_test_set'/k), cv2.IMREAD_COLOR)
        if img is None:
            skipped += len(by_key[k]); continue
        for i in by_key[k]:
            if i >= len(det.get(k, [])):
                skipped += 1; continue
            buf.append((k, i, build(img, det[k][i]['points'])))
            if len(buf) == batch:
                flush()
                if len(rows) % (batch * 20) == 0:
                    print(f'[{name}] {len(rows)}/{len(items)} {time.time() - t0:.0f}s', flush=True)
    if buf:
        flush()
    ref = json.loads((ROOT/'runs/research_20261109/vlm_ir_full_out.json').read_text(encoding='utf-8'))['scores']
    diffs = [abs(r[2] - float(ref[r[0]][r[1]])) for r in rows if r[0] in ref and r[1] < len(ref[r[0]])]
    repro = {'n': len(diffs), 'mean_abs_diff_vs_full': round(float(np.mean(diffs)), 5) if diffs else None,
             'min_token_mass_binary': min(r[5] for r in rows) if rows else None, 'min_token_mass_graded': min(r[6] for r in rows) if rows else None}
    out_path.write_text(json.dumps({'model': MODELS[name][0], 'fields': ['key', 'obj', 'p_yes', 'E_grade', 'p_45', 'mass_yn', 'mass_digits'],
                                    'rows': rows, 'skipped': skipped, 'repro': repro, 'sec': round(time.time() - t0)}), encoding='utf-8')
    print(f'[{name}] done {len(rows)} rows, skipped {skipped}, {time.time() - t0:.0f}s, repro {repro}', flush=True)
    del model, proc
    gc.collect(); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='8b,32b')
    ap.add_argument('--items', required=True, help='[[測試影像鍵, det 物件編號], ...] 的 JSON（相對 ROOT 或絕對路徑）')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--view', default='crop', choices=('crop', 'full'), help='crop＝模組周圍兩倍、448×448（現行）；full＝整張影格畫綠框（11/17，標註者看的畫面）')
    a = ap.parse_args()
    items = json.loads((ROOT/a.items).read_text(encoding='utf-8'))
    if a.limit:
        items = items[:a.limit]
    det = json.loads((ROOT/'runs/submit/v5c/det_ir.json').read_text(encoding='utf-8'))['pred']
    out_dir = ROOT/a.out_dir; out_dir.mkdir(parents=True, exist_ok=True)
    names = [m.strip() for m in a.models.split(',') if m.strip()]
    for name in names:
        if name not in MODELS:
            raise SystemExit(f'unknown model {name}')
        p = out_dir/(f'vlm_grade_{name}.json' if a.view == 'crop' else f'vlm_grade_{name}_{a.view}.json')
        if p.exists():
            raise SystemExit(f'refusing to overwrite {p}')
    print(f'[setup] items={len(items)} models={names} view={a.view}', flush=True)
    for name in names:
        run(name, items, det, out_dir/(f'vlm_grade_{name}.json' if a.view == 'crop' else f'vlm_grade_{name}_{a.view}.json'), a.batch, a.view)


if __name__ == '__main__':
    main()
