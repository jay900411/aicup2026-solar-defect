#!/usr/bin/env python3
"""診斷漏掉的異常：對每個 GT 異常，找 IoU 最大的預測框，列出其 IoU、分類器給的異常機率、所屬群組與影格；並列出誤報（預測異常但 GT 為正常）。
用法: python -X utf8 tools/diagnose_misses.py --train <.../train> --mod IR --det <pred.json> --cls <cls.json> --thr 0.3"""
import argparse, json, os, sys, collections
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.data.labelme import load_train_gt
from spkit.data.splits import load_groups
from spkit.eval.kit_metric import to_polygon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--mod", required=True); ap.add_argument("--det", required=True); ap.add_argument("--cls", required=True)
    ap.add_argument("--groups", required=True); ap.add_argument("--thr", type=float, default=0.3)
    a = ap.parse_args()
    anomaly = "hotspot" if a.mod == "IR" else "crack"
    ai = 1 if anomaly == "hotspot" else 2
    det = json.load(open(a.det, encoding="utf-8"))["pred"]
    cls = json.load(open(a.cls, encoding="utf-8"))
    groups = load_groups(a.groups)
    frames = [os.path.splitext(os.path.basename(k))[0] for k in det]
    gt = load_train_gt(a.train, frames=frames, modalities=(a.mod,))
    misses, hits, fps = [], [], []
    for k, objs in det.items():
        polys = [to_polygon(o["points"]) for o in objs]
        probs = {int(c["obj"]): c["p_cls"][ai] for c in cls.get(k, [])}
        fr = os.path.splitext(os.path.basename(k))[0]
        g_anom = [g for g in gt[k] if g["label"] == anomaly]
        used = set()
        for g in g_anom:
            gp = to_polygon(g["points"]); best, bi = 0.0, -1
            for i, p in enumerate(polys):
                if p is None or not gp.intersects(p):
                    continue
                inter = gp.intersection(p).area; iou = inter / (gp.area + p.area - inter)
                if iou > best:
                    best, bi = iou, i
            pr = probs.get(bi, 0.0) if bi >= 0 else 0.0
            rec = (fr, groups.get(fr, "?"), round(best, 3), round(pr, 3), round(gp.area), g.get("reason", "")[:18])
            (hits if (best >= 0.5 and pr >= a.thr) else misses).append(rec)
            if bi >= 0:
                used.add(bi)
        for i, o in enumerate(objs):
            if probs.get(i, 0.0) >= a.thr and i not in used:
                fps.append((fr, groups.get(fr, "?"), round(probs[i], 3)))
    print(f"[{a.mod}] GT {anomaly}: {len(hits) + len(misses)} | hits={len(hits)} misses={len(misses)} | false positives={len(fps)} (thr={a.thr})")
    print(" misses by group:", dict(collections.Counter(m[1] for m in misses)), "| hits by group:", dict(collections.Counter(h[1] for h in hits)))
    print(" misses with no box IoU>=0.5:", sum(1 for m in misses if m[2] < 0.5), "| misses with box but low prob:", sum(1 for m in misses if m[2] >= 0.5))
    print(" miss list (frame, group, best IoU, p_anomaly, gt area px, reason):")
    for m in sorted(misses, key=lambda x: x[3]):
        print("   ", m)
    print(" false positives (frame, group, p):", fps[:15])


if __name__ == "__main__":
    main()
