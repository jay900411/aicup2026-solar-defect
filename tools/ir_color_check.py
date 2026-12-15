#!/usr/bin/env python3
"""檢查 IR 影像有多少是偽彩色；對彩色影像取出色盤（依亮度排序的代表色）與縮圖拼貼。
用法: python -I -X utf8 tools/ir_color_check.py --image-dir <IR/image> [--sheet out.jpg] [--palette out.csv]"""
import argparse, os, csv
import numpy as np, cv2

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--image-dir', required=True); ap.add_argument('--sheet', default=None); ap.add_argument('--palette', default=None)
    ap.add_argument('--thresh', type=float, default=2.0)
    a = ap.parse_args()
    fs = sorted(f for f in os.listdir(a.image_dir) if f.lower().endswith('.jpg'))
    colored = []; diffs = []
    for f in fs:
        im = cv2.imread(os.path.join(a.image_dir, f), cv2.IMREAD_COLOR)
        b, g, r = [im[..., i].astype(np.int32) for i in range(3)]
        nb = (im.max(2) > 8)
        d = (np.abs(r - g) + np.abs(g - b) + np.abs(r - b))[nb].mean() / 3 if nb.any() else 0.0
        diffs.append(d)
        if d > a.thresh: colored.append((f, d))
    diffs = np.array(diffs)
    print(f'[files] {len(fs)} ; colored (mean channel diff > {a.thresh}): {len(colored)} ; diff percentiles p50={np.percentile(diffs,50):.2f} p90={np.percentile(diffs,90):.2f} max={diffs.max():.2f}')
    print('[diff histogram]', np.histogram(diffs, bins=[0, 0.5, 1, 2, 5, 10, 20, 50, 100, 1000])[0].tolist())
    if colored:
        print('[colored examples]', [(f, round(d, 1)) for f, d in colored[:12]])
        # 色盤：把所有彩色影像的非黑像素取樣，依亮度分 64 階，每階取中位數顏色
        samples = []
        for f, _ in colored[:40]:
            im = cv2.imread(os.path.join(a.image_dir, f), cv2.IMREAD_COLOR); nb = im.max(2) > 8
            px = im[nb][::97]; samples.append(px)
        px = np.concatenate(samples); lum = (0.299 * px[:, 2] + 0.587 * px[:, 1] + 0.114 * px[:, 0])
        order = np.argsort(lum); px = px[order]; lum = lum[order]
        bins = np.linspace(0, len(px), 65).astype(int)
        rows = []
        for i in range(64):
            seg = px[bins[i]:bins[i + 1]]
            if len(seg) == 0: continue
            med = np.median(seg, axis=0); rows.append((i, float(lum[bins[i]:bins[i + 1]].mean()), int(med[2]), int(med[1]), int(med[0])))
        print('[palette by luminance: bin, lum, R, G, B]')
        for r in rows[::4]: print('  ', r)
        if a.palette:
            with open(a.palette, 'w', newline='') as f: w = csv.writer(f); w.writerow(['bin', 'lum', 'R', 'G', 'B']); w.writerows(rows)
        if a.sheet:
            tiles = []
            for f, d in colored[:6]:
                im = cv2.imread(os.path.join(a.image_dir, f), cv2.IMREAD_COLOR); im = cv2.resize(im, (480, 384))
                cv2.putText(im, f'{f} diff={d:.1f}', (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1); tiles.append(im)
            while len(tiles) % 3: tiles.append(np.zeros((384, 480, 3), np.uint8))
            sheet = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]); cv2.imwrite(a.sheet, sheet, [cv2.IMWRITE_JPEG_QUALITY, 75]); print('[sheet]', a.sheet)

if __name__ == '__main__':
    main()
