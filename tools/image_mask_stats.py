#!/usr/bin/env python3
"""無標註的影像統計（給 test 用）：尺寸、非黑比例、連通區塊數。用法: python -I -X utf8 tools/image_mask_stats.py --image-dir <dir> [--n 100]"""
import argparse, os, random, statistics
import numpy as np, cv2

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--image-dir', required=True); ap.add_argument('--n', type=int, default=100); ap.add_argument('--thresh', type=int, default=8)
    a = ap.parse_args(); random.seed(0)
    fs = sorted(f for f in os.listdir(a.image_dir) if f.lower().endswith('.jpg')); random.shuffle(fs); fs = fs[:a.n]
    sizes = collections = {}; nb = []; cc = []
    for f in fs:
        im = cv2.imread(os.path.join(a.image_dir, f), 0)
        if im is None: continue
        sizes[im.shape] = sizes.get(im.shape, 0) + 1
        m = (im > a.thresh).astype(np.uint8); nb.append(m.mean())
        k = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); n, _ = cv2.connectedComponents(k); cc.append(n - 1)
    def q(v): v = sorted(v); n = len(v); return f'n={n} mean={statistics.mean(v):.3f} p10={v[int(0.1*n)]:.3f} p50={v[n//2]:.3f} p90={v[int(0.9*n)]:.3f}'
    print('[sizes]', sizes); print('[nonblack frac]', q(nb)); print('[connected components]', q(cc))

if __name__ == '__main__':
    main()
