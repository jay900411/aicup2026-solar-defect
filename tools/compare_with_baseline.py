#!/usr/bin/env python3
"""我們的提交檔 vs 官方 baseline 提交檔（同一測試集）：異常（hotspot／crack）兩邊都有、只有我們、只有 baseline 的數量與各測試段分布，
並把「只有 baseline 有」與「只有我們有」的異常框以原解析度剪下拼貼，供人眼判斷誰對。
用法: python -X utf8 tools/compare_with_baseline.py --root <vision 根> --ours <submission.json> --base <baseline submission.json> --segments <test_segments.json> --out-prefix <runs/explore/cmp>"""
import argparse, collections, json, os, random, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.eval.kit_metric import to_polygon


def crop(img, pts, H=240):
    q = np.asarray(pts, np.float32)
    if len(q) == 2:
        (x0, y0), (x1, y1) = q; q = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    x0, y0 = np.floor(q.min(0)).astype(int); x1, y1 = np.ceil(q.max(0)).astype(int)
    pad = 6; h, w = img.shape[:2]
    sub = img[max(y0 - pad, 0):min(y1 + pad, h), max(x0 - pad, 0):min(x1 + pad, w)]
    if sub.size == 0:
        return np.zeros((H, H // 2, 3), np.uint8)
    s = H / max(sub.shape[0], 1)
    return cv2.resize(sub, (max(int(sub.shape[1] * s), 1), H))


def sheet(items, root, out, n=24, seed=0):
    rng = random.Random(seed); items = list(items); rng.shuffle(items); items = items[:n]
    tiles = []
    for k, o, tag in items:
        img = cv2.imread(os.path.join(root, "data", "test", "9_30_test_set", *k.split("/")), cv2.IMREAD_COLOR)
        t = crop(img, o["points"]); cv2.putText(t, f"{os.path.basename(k)[:-4]} {tag}", (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(t)
    if not tiles:
        return
    W = max(t.shape[1] for t in tiles); tiles = [np.hstack([t, np.zeros((t.shape[0], W - t.shape[1], 3), np.uint8)]) for t in tiles]
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("[sheet]", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--ours", required=True); ap.add_argument("--base", required=True)
    ap.add_argument("--segments", required=True); ap.add_argument("--out-prefix", required=True); ap.add_argument("--iou", type=float, default=0.3)
    a = ap.parse_args()
    ours = json.load(open(a.ours, encoding="utf-8")); base = json.load(open(a.base, encoding="utf-8"))
    seg_of = {}
    for sg in json.load(open(a.segments, encoding="utf-8")):
        for f in sg["frames"]:
            seg_of[f] = sg["seg"] if sg["seg"] < 8 else "other"
    stats = collections.defaultdict(collections.Counter)
    only_base, only_ours = collections.defaultdict(list), collections.defaultdict(list)
    for k in ours:
        fr = os.path.splitext(os.path.basename(k))[0]; sg = seg_of.get(fr, "other")
        for cls in ("hotspot", "crack"):
            A = [o for o in ours.get(k, []) if o["label"] == cls]; B = [o for o in base.get(k, []) if o["label"] == cls]
            PA = [to_polygon(o["points"]) for o in A]; PB = [to_polygon(o["points"]) for o in B]
            usedB = set()
            for i, pa in enumerate(PA):
                hit = None
                for j, pb in enumerate(PB):
                    if j in usedB or pa is None or pb is None or not pa.intersects(pb):
                        continue
                    inter = pa.intersection(pb).area; iou = inter / (pa.area + pb.area - inter)
                    if iou >= a.iou:
                        hit = j; break
                if hit is None:
                    stats[cls][("ours_only", sg)] += 1; only_ours[cls].append((k, A[i], "ours"))
                else:
                    usedB.add(hit); stats[cls][("both", sg)] += 1
            for j, o in enumerate(B):
                if j not in usedB:
                    stats[cls][("base_only", sg)] += 1; only_base[cls].append((k, o, "base"))
    for cls in ("hotspot", "crack"):
        segs = sorted({sg for (_, sg) in stats[cls]}, key=lambda x: (isinstance(x, str), x))
        print(f"===== {cls} =====  (both / ours_only / base_only)")
        tot = collections.Counter()
        for sg in segs:
            b, o, s = stats[cls][("both", sg)], stats[cls][("ours_only", sg)], stats[cls][("base_only", sg)]
            tot["both"] += b; tot["ours"] += o; tot["base"] += s
            print(f"  seg {sg}: {b} / {o} / {s}")
        print(f"  total: both {tot['both']}, ours-only {tot['ours']}, baseline-only {tot['base']}")
        sheet(only_base[cls], a.root, f"{a.out_prefix}_{cls}_baseonly.jpg")
        sheet(only_ours[cls], a.root, f"{a.out_prefix}_{cls}_oursonly.jpg")


if __name__ == "__main__":
    main()
