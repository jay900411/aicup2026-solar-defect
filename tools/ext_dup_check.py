"""外部資料和測試影像的重複比對（在 5090 上執行，CPU）。外部資料下載後、任何訓練之前必跑。

用法：python -I -B -X utf8 tools/ext_dup_check.py --ext-dir <外部影像資料夾> --test-hash runs/research_20261113/test_dhash.json \
        --test-root <含 IR/、EO/ 的測試資料夾> --out <結果 json>
- 第一段：外部每張影像的 64 位元 dHash（縮到 9×8 灰階，對非等比縮放、JPEG 重壓不敏感），和測試影像 8 種翻轉／旋轉變體的
  dHash 比漢明距離，≤ HAM（預設 6）列為候選。
- 第二段：候選逐一用對應變體縮到 128×102 灰階算正規化互相關，≥ NCC（預設 0.90）＝確認重複。
- 規則（11/13 登記）：只要有一張確認重複，整份外部資料都不用（同源，等於拿到測試標註）；結果檔列出所有候選與確認對。
只讀影像像素算雜湊與相關，不看內容、不讀任何測試標註。測試雜湊由 test_dhash.json 提供（`tools/test_dhash.py` 產生）。
"""
import argparse
import json
import pathlib

import cv2
import numpy as np

VARS = {'id': lambda g: g, 'fh': lambda g: cv2.flip(g, 1), 'fv': lambda g: cv2.flip(g, 0), 'r180': lambda g: cv2.rotate(g, cv2.ROTATE_180),
        'r90': lambda g: cv2.rotate(g, cv2.ROTATE_90_CLOCKWISE), 'r270': lambda g: cv2.rotate(g, cv2.ROTATE_90_COUNTERCLOCKWISE),
        'tr': lambda g: cv2.transpose(g), 'atr': lambda g: cv2.flip(cv2.transpose(g), -1)}


def dhash(g):
    s = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return int(''.join('1' if b else '0' for b in bits), 2)


def ncc(a, b):
    a = cv2.resize(a, (128, 102), interpolation=cv2.INTER_AREA).astype(np.float32); b = cv2.resize(b, (128, 102), interpolation=cv2.INTER_AREA).astype(np.float32)
    a -= a.mean(); b -= b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ext-dir', required=True); ap.add_argument('--test-hash', required=True); ap.add_argument('--test-root', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--ham', type=int, default=6); ap.add_argument('--ncc', type=float, default=0.90)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    th = json.loads(pathlib.Path(a.test_hash).read_text(encoding='utf-8'))
    test_keys = list(th)
    H = np.array([[int(th[k]['h'][v], 16) for v in VARS] for k in test_keys], dtype=np.uint64)
    Hb = H.view(np.uint8).reshape(len(test_keys), len(VARS), 8)  # 向量化位元計數：同一 dtype 的位元組視圖做 XOR 再 unpackbits
    exts = sorted(p for p in pathlib.Path(a.ext_dir).rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'))
    cands, confirmed = [], []
    for p in exts:
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            continue
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        hb = np.array([dhash(g)], dtype=np.uint64).view(np.uint8)
        ham = np.unpackbits(np.bitwise_xor(Hb, hb), axis=-1).sum(-1)
        for ti, vi in zip(*np.where(ham <= a.ham)):
            k, v = test_keys[ti], list(VARS)[vi]
            tg = cv2.imread(str(pathlib.Path(a.test_root)/pathlib.Path(*k.split('/')[1:])), cv2.IMREAD_GRAYSCALE)
            r = ncc(VARS[v](tg), g) if tg is not None else None
            rec = {'ext': str(p), 'test': k, 'variant': v, 'hamming': int(ham[ti, vi]), 'ncc': None if r is None else round(r, 4)}
            cands.append(rec)
            if r is not None and r >= a.ncc:
                confirmed.append(rec)
    rep = {'ext_images': len(exts), 'candidates': len(cands), 'confirmed': len(confirmed),
           'decision': 'DO NOT USE: confirmed duplicates of test images' if confirmed else 'no duplicates found',
           'confirmed_pairs': confirmed[:200], 'candidate_pairs': cands[:500]}
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({k: rep[k] for k in ('ext_images', 'candidates', 'confirmed', 'decision')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
