#!/usr/bin/env python3
"""缺陷再辨識（defect re-identification）可行性：測試集會重拍訓練集的同一批實體缺陷模組。
把模組以原圖透視攤平（統一大小），用「去格線」後的亮斑／暗斑關鍵點做 SIFT 比對＋RANSAC 單應性，
看同一片缺陷模組在不同影格之間的 inlier 數，是否明顯高於「缺陷模組 vs 正常模組」。
用法: python -X utf8 tools/defect_reid.py --train <.../train> --groups <csv> --group G01 [--size 192x320] [--n-neg 300]"""
import argparse, json, os, random, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.data.splits import load_groups
from spkit.data.crops import ordered_quad


def warp(img, pts, W, H):
    q = ordered_quad(pts)
    M = cv2.getPerspectiveTransform(q, np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32))
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_AREA)


def degrid(g):
    """去掉規則格線（細白線）：灰階做開運算估背景，再取「與背景差」的絕對值，留下斑點類結構。"""
    g = g.astype(np.float32)
    bg = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    bg = cv2.GaussianBlur(bg, (0, 0), 3)
    d = np.abs(g - bg)
    d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # 去細線
    return np.clip(d * 3, 0, 255).astype(np.uint8)


def match(sift, a, b):
    ka, da = sift.detectAndCompute(a, None); kb, db = sift.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 4 or len(kb) < 4:
        return 0
    m = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 4:
        return 0
    pa = np.float32([ka[g.queryIdx].pt for g in good]); pb = np.float32([kb[g.trainIdx].pt for g in good])
    H, mask = cv2.findHomography(pa, pb, cv2.RANSAC, 6.0)
    return int(mask.sum()) if mask is not None else 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--train", required=True); ap.add_argument("--groups", required=True); ap.add_argument("--group", default="G01")
    ap.add_argument("--size", default="192x320"); ap.add_argument("--n-neg", type=int, default=300); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); rng = random.Random(a.seed); W, H = [int(v) for v in a.size.split("x")]
    g = load_groups(a.groups); sift = cv2.SIFT_create(nfeatures=300)
    pos, neg = [], []
    for f in sorted(x for x in g if g[x] == a.group):
        j = json.load(open(os.path.join(a.train, "EO", "label", f + ".json"), encoding="utf-8")); img = cv2.imread(os.path.join(a.train, "EO", "image", f + ".jpg"))
        for s in j["shapes"]:
            c = degrid(cv2.cvtColor(warp(img, s["points"], W, H), cv2.COLOR_BGR2GRAY))
            (pos if s["label"] == "crack" else neg).append((f, c))
    rng.shuffle(neg); neg = neg[:a.n_neg]
    print(f"[{a.group}] crack crops {len(pos)} normal crops {len(neg)}", flush=True)
    # 正對：同一片缺陷、不同影格；負對：缺陷 vs 正常
    pp = [match(sift, pos[i][1], pos[j][1]) for i in range(len(pos)) for j in range(i + 1, len(pos)) if pos[i][0] != pos[j][0]]
    pn = [max(match(sift, n[1], p[1]) for p in pos[::max(1, len(pos) // 8)]) for n in neg]
    pp, pn = np.array(pp), np.array(pn)
    print(f" crack↔crack (different frames) inliers: p10 {np.percentile(pp,10):.0f} p50 {np.median(pp):.0f} p90 {np.percentile(pp,90):.0f} (n={len(pp)})")
    print(f" normal↔crack-gallery max inliers:       p50 {np.median(pn):.0f} p90 {np.percentile(pn,90):.0f} p99 {np.percentile(pn,99):.0f} max {pn.max()} (n={len(pn)})")
    for t in (6, 8, 10, 12, 15, 20):
        print(f"  thr {t}: crack-pair recall {np.mean(pp >= t):.3f} | normal false-match rate {np.mean(pn >= t):.3f}")


if __name__ == "__main__":
    main()
