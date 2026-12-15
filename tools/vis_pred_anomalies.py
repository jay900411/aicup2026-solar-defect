#!/usr/bin/env python3
"""把測試集預測的異常模組（或某段機率最高的模組）以原解析度攤平後並排，檢視模型在新航次看到的是什麼。
用法: python -X utf8 tools/vis_pred_anomalies.py --root <vision 根> --det <det.json> --cls <cls.json> --mod EO --out <jpg> [--segments <json> --seg 1] [--top 12]"""
import argparse, json, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.data.crops import ordered_quad


def warp_native(img, pts, H=260):
    q = ordered_quad(pts); w = int(np.linalg.norm(q[1] - q[0])); h = int(np.linalg.norm(q[3] - q[0]))
    M = cv2.getPerspectiveTransform(q, np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32))
    out = cv2.warpPerspective(img, M, (max(w, 1), max(h, 1))); s = H / max(h, 1)
    return cv2.resize(out, (max(int(w * s), 1), H))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--det", required=True); ap.add_argument("--cls", required=True); ap.add_argument("--mod", default="EO")
    ap.add_argument("--out", required=True); ap.add_argument("--segments", default=None); ap.add_argument("--seg", type=int, default=None); ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args()
    ai = 2 if a.mod == "EO" else 1
    det = json.load(open(a.det, encoding="utf-8"))["pred"]; cls = json.load(open(a.cls, encoding="utf-8"))
    frames = None
    if a.segments is not None and a.seg is not None:
        frames = set(json.load(open(a.segments, encoding="utf-8"))[a.seg]["frames"])
    cand = []
    for k, objs in cls.items():
        if frames is not None and os.path.splitext(os.path.basename(k))[0] not in frames:
            continue
        for o in objs:
            cand.append((o["p_cls"][ai], k, int(o["obj"])))
    cand.sort(reverse=True)
    tiles = []
    for p, k, i in cand[:a.top]:
        img = cv2.imread(os.path.join(a.root, "data", "test", "9_30_test_set", *k.split("/")), cv2.IMREAD_COLOR)
        t = warp_native(img, det[k][i]["points"])
        cv2.putText(t, f"{os.path.basename(k)[:-4]} p{p:.2f}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(t)
    W = max(t.shape[1] for t in tiles)
    tiles = [np.hstack([t, np.zeros((t.shape[0], W - t.shape[1], 3), np.uint8)]) for t in tiles]
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(a.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85]); print("[sheet]", a.out, sheet.shape, "top p:", [round(c[0], 3) for c in cand[:a.top]])


if __name__ == "__main__":
    main()
