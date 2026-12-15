#!/usr/bin/env python3
"""測試集 EO 視覺化：某段的影像，畫模組框（綠）、預測裂縫（紅，p≥0.5）、裂縫機率最高的 3 片（黃，標 p）；並統計各段的預測裂縫數。
用法: python -X utf8 tools/vis_test_eo.py --root <vision 根> --segments <test_segments.json> --det <det_eo.json> --cls <cls_eo.json> --seg 1 --out <jpg> [--n 6]"""
import argparse, collections, json, os, random, sys
import numpy as np, cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--segments", required=True); ap.add_argument("--det", required=True); ap.add_argument("--cls", required=True)
    ap.add_argument("--seg", type=int, default=1); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=6); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); rng = random.Random(a.seed)
    segs = json.load(open(a.segments, encoding="utf-8")); det = json.load(open(a.det, encoding="utf-8"))["pred"]; cls = json.load(open(a.cls, encoding="utf-8"))
    key = lambda f: f"test/EO/image/{f}.jpg"
    def probs(f): return {int(o["obj"]): o["p_cls"][2] for o in cls.get(key(f), [])}
    print("predicted cracks (p>=0.5) per segment:")
    for sg in segs[:12]:
        n = sum(1 for f in sg["frames"] for p in probs(f).values() if p >= 0.5)
        hi = sum(1 for f in sg["frames"] for p in probs(f).values() if p >= 0.1)
        print(f"  seg {sg['seg']:3d} frames {len(sg['frames']):4d} nn {sg['nn_votes'][:2]} cracks {n} (p>=0.1: {hi})")
    frames = list(segs[a.seg]["frames"]); rng.shuffle(frames); frames = frames[:a.n]
    tiles = []
    d = os.path.join(a.root, "data", "test", "9_30_test_set", "test", "EO", "image")
    for f in frames:
        img = cv2.imread(os.path.join(d, f + ".jpg"), cv2.IMREAD_COLOR)
        objs = det.get(key(f), []); pr = probs(f)
        order = sorted(range(len(objs)), key=lambda i: -pr.get(i, 0))[:3]
        for i, o in enumerate(objs):
            q = np.round(np.asarray(o["points"], np.float32)).astype(np.int32)
            p = pr.get(i, 0.0)
            col = (0, 0, 255) if p >= 0.5 else ((0, 255, 255) if i in order else (0, 200, 0))
            cv2.polylines(img, [q], True, col, 4 if (p >= 0.5 or i in order) else 2)
            if i in order:
                cv2.putText(img, f"{p:.2f}", tuple(int(v) for v in q.mean(0)), cv2.FONT_HERSHEY_SIMPLEX, 1.4, col, 3)
        cv2.putText(img, f"{f} seg{a.seg}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 0), 4)
        tiles.append(cv2.resize(img, (960, 540)))
    while len(tiles) % 2:
        tiles.append(np.zeros((540, 960, 3), np.uint8))
    sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    cv2.imwrite(a.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 80]); print("[sheet]", a.out, sheet.shape)


if __name__ == "__main__":
    main()
