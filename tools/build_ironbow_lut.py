#!/usr/bin/env python3
"""從測試集彩色 IR 建 Ironbow 查表並驗證。
用法: python -I -X utf8 tools/build_ironbow_lut.py --test-ir <test/IR/image> --train-ir <train/IR/image> --out <derived/ironbow_lut.json> [--sheet out.jpg]
驗證：(1) 彩色測試圖轉灰階後的強度分布 vs 灰階測試圖；(2) 灰階訓練圖 上色 → JPEG → 反轉 的像素誤差。"""
import argparse, os, random, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.data.ironbow import is_colored, fit_palette, nearest_index, fit_index_to_gray, IronbowLUT, BLACK_T


def pct(h, q):
    c = np.cumsum(h) / h.sum()
    return int(np.searchsorted(c, q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-ir", required=True)
    ap.add_argument("--train-ir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--n-val", type=int, default=60)
    a = ap.parse_args()
    random.seed(0)
    fs = sorted(f for f in os.listdir(a.test_ir) if f.lower().endswith(".jpg"))
    colored, gray_test = [], []
    for f in fs:
        im = cv2.imread(os.path.join(a.test_ir, f), cv2.IMREAD_COLOR)
        (colored if is_colored(im) else gray_test).append((f, im))
    print(f"[test IR] colored={len(colored)} gray={len(gray_test)}")
    px = np.concatenate([im[im.max(2) > BLACK_T][::23] for _, im in colored])
    print("[palette] samples", px.shape)
    pal = fit_palette(px)
    idx_hist = np.zeros(256)
    for _, im in colored:
        idx = nearest_index(im, pal)
        idx_hist += np.bincount(idx[(im.max(2) > BLACK_T) & (idx >= 0)].ravel(), minlength=256)[:256]
    gray_hist = np.zeros(256)
    for _, im in gray_test:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        gray_hist += np.bincount(g[g > BLACK_T].ravel(), minlength=256)
    tfs = sorted(f for f in os.listdir(a.train_ir) if f.lower().endswith(".jpg"))
    train_hist = np.zeros(256)
    for f in tfs:
        g = cv2.imread(os.path.join(a.train_ir, f), 0)
        train_hist += np.bincount(g[g > BLACK_T].ravel(), minlength=256)
    print("[gray dist] test-gray p10/p50/p90 =", [pct(gray_hist, q) for q in (0.1, 0.5, 0.9)], "| train p10/p50/p90 =", [pct(train_hist, q) for q in (0.1, 0.5, 0.9)])
    lut = IronbowLUT(pal, fit_index_to_gray(idx_hist, gray_hist))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    lut.save(a.out)
    print("[out]", a.out)
    conv_hist = np.zeros(256)
    for _, im in colored[:60]:
        g = lut.to_gray(im)
        conv_hist += np.bincount(g[g > BLACK_T].ravel(), minlength=256)
    print("[check1] colored→gray p10/p50/p90 =", [pct(conv_hist, q) for q in (0.1, 0.5, 0.9)])
    errs = []
    for f in random.sample(tfs, min(a.n_val, len(tfs))):
        g = cv2.imread(os.path.join(a.train_ir, f), 0)
        g2 = lut.to_gray(lut.colorize(g, 90))
        m = g > BLACK_T
        errs.append(np.abs(g[m].astype(int) - g2[m].astype(int)))
    e = np.concatenate(errs)
    print(f"[check2] round-trip abs error: mean={e.mean():.2f} p50={np.median(e):.0f} p90={np.percentile(e, 90):.0f} p99={np.percentile(e, 99):.0f} (0-255)")
    if a.sheet:
        tiles = []
        for f, im in colored[:3]:
            g = lut.to_gray(im)
            tiles.append(np.hstack([cv2.resize(im, (480, 384)), cv2.cvtColor(cv2.resize(g, (480, 384)), cv2.COLOR_GRAY2BGR)]))
        for f in random.sample(tfs, 2):
            g = cv2.imread(os.path.join(a.train_ir, f), 0)
            col = lut.colorize(g, 90)
            g2 = lut.to_gray(col)
            tiles.append(np.hstack([cv2.cvtColor(cv2.resize(g, (320, 384)), cv2.COLOR_GRAY2BGR), cv2.resize(col, (320, 384)), cv2.cvtColor(cv2.resize(g2, (320, 384)), cv2.COLOR_GRAY2BGR)]))
        cv2.imwrite(a.sheet, np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 75])
        print("[sheet]", a.sheet)


if __name__ == "__main__":
    main()
