#!/usr/bin/env python3
"""驗證「標註框以外全塗黑」並量化：非黑區域 vs GT 多邊形的覆蓋關係、連通元件數 vs GT 數；另輸出一張縮圖拼貼（畫上 GT）供人眼檢查。
用法: python -I -X utf8 tools/blackout_check.py --image-dir <train/EO/image> --label-dir <train/EO/label> --n 40 --sheet out.jpg --seed 0
"""
import argparse, json, os, random, statistics
import numpy as np, cv2

def load_labelme(p):
    with open(p, encoding='utf-8') as f: j = json.load(f)
    shapes = [(s.get('label'), np.array(s['points'], dtype=np.float32), s.get('reason')) for s in j.get('shapes', [])]
    return j.get('imageWidth'), j.get('imageHeight'), shapes

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--image-dir', required=True); ap.add_argument('--label-dir', required=True)
    ap.add_argument('--n', type=int, default=40); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--sheet', default=None)
    ap.add_argument('--thresh', type=int, default=8); ap.add_argument('--sheet-n', type=int, default=6); ap.add_argument('--anomaly-first', action='store_true')
    a = ap.parse_args(); random.seed(a.seed)
    names = sorted(os.path.splitext(f)[0] for f in os.listdir(a.image_dir) if f.lower().endswith('.jpg'))
    labels = {os.path.splitext(f)[0] for f in os.listdir(a.label_dir) if f.lower().endswith('.json')}
    print(f'[files] images={len(names)} labels={len(labels)} images_without_label={len(set(names)-labels)} labels_without_image={len(labels-set(names))}')
    pick = names[:]; random.shuffle(pick)
    if a.anomaly_first:
        def has_anom(n):
            try: return any(l in ('hotspot', 'crack') for l, _, _ in load_labelme(os.path.join(a.label_dir, n + '.json'))[2])
            except Exception: return False
        pick = [n for n in pick if has_anom(n)] + [n for n in pick if not has_anom(n)]
    pick = pick[:a.n]
    stats = {'nonblack_frac': [], 'gt_union_frac': [], 'gt_in_nonblack': [], 'nonblack_in_gt': [], 'cc_count': [], 'gt_count': [], 'sizes': set(), 'cc_eq_gt': 0}
    tiles = []
    for n in pick:
        img = cv2.imread(os.path.join(a.image_dir, n + '.jpg'), cv2.IMREAD_COLOR)
        if img is None: print('[skip] cannot read', n); continue
        H, W = img.shape[:2]; stats['sizes'].add((W, H))
        try: lw, lh, shapes = load_labelme(os.path.join(a.label_dir, n + '.json'))
        except Exception as e: print('[skip] label', n, e); continue
        if (lw, lh) != (W, H): print(f'[warn] size mismatch {n}: json {lw}x{lh} vs image {W}x{H}')
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); nonblack = (gray > a.thresh).astype(np.uint8)
        gt = np.zeros((H, W), np.uint8)
        for lab, pts, _ in shapes:
            if len(pts) >= 3: cv2.fillPoly(gt, [pts.astype(np.int32)], 1)
            elif len(pts) == 2: x0, y0 = pts.min(0); x1, y1 = pts.max(0); cv2.rectangle(gt, (int(x0), int(y0)), (int(x1), int(y1)), 1, -1)
        nb = nonblack.sum(); g = gt.sum(); inter = int(np.logical_and(nonblack, gt).sum())
        stats['nonblack_frac'].append(nb / (H * W)); stats['gt_union_frac'].append(g / (H * W))
        stats['gt_in_nonblack'].append(inter / g if g else float('nan')); stats['nonblack_in_gt'].append(inter / nb if nb else float('nan'))
        k = cv2.morphologyEx(nonblack, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        ncc, _ = cv2.connectedComponents(k); ncc -= 1
        stats['cc_count'].append(ncc); stats['gt_count'].append(len(shapes)); stats['cc_eq_gt'] += int(ncc == len(shapes))
        if a.sheet and len(tiles) < a.sheet_n:
            vis = img.copy()
            for lab, pts, reason in shapes:
                col = (0, 255, 0) if lab == 'solar_panel' else (0, 0, 255) if lab == 'hotspot' else (255, 0, 255)
                if len(pts) >= 3: cv2.polylines(vis, [pts.astype(np.int32)], True, col, 2)
                elif len(pts) == 2: x0, y0 = pts.min(0); x1, y1 = pts.max(0); cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)), col, 2)
            s = 480 / max(H, W); vis = cv2.resize(vis, (int(W * s), int(H * s)))
            cv2.putText(vis, f'{n} {W}x{H} gt={len(shapes)} cc={ncc}', (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            canvas = np.zeros((480, 480, 3), np.uint8); canvas[:vis.shape[0], :vis.shape[1]] = vis; tiles.append(canvas)
    def q(v):
        v = [x for x in v if x == x]; v.sort(); n = len(v)
        return f'n={n} mean={statistics.mean(v):.3f} p10={v[int(0.1*n)]:.3f} p50={v[n//2]:.3f} p90={v[int(0.9*n)]:.3f}' if v else 'n/a'
    print('[sizes]', sorted(stats['sizes'])[:10], '...' if len(stats['sizes']) > 10 else '')
    print('[nonblack fraction of image]', q(stats['nonblack_frac']))
    print('[GT union fraction of image]', q(stats['gt_union_frac']))
    print('[fraction of GT area that is non-black]', q(stats['gt_in_nonblack']))
    print('[fraction of non-black area inside GT]', q(stats['nonblack_in_gt']))
    print('[connected components vs GT count] cc==gt in', stats['cc_eq_gt'], 'of', len(stats['cc_count']),
          '| cc:', q(stats['cc_count']), '| gt:', q(stats['gt_count']))
    if a.sheet and tiles:
        rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
        if len(rows) > 1 and rows[-1].shape[1] != rows[0].shape[1]: rows[-1] = np.hstack([rows[-1], np.zeros((480, rows[0].shape[1] - rows[-1].shape[1], 3), np.uint8)])
        sheet = np.vstack(rows); cv2.imwrite(a.sheet, sheet, [cv2.IMWRITE_JPEG_QUALITY, 70]); print('[sheet]', a.sheet, sheet.shape)

if __name__ == '__main__':
    main()
