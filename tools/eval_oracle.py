#!/usr/bin/env python3
"""定位上界實驗：把 GT 自己、GT 的軸對齊框、GT 的最小面積矩形當預測，用 kit 指標算分（看矩形／旋轉矩形的天花板）。
用法: python -I -X utf8 tools/eval_oracle.py --train <.../train> --groups <train_groups.csv> --fold A"""
import argparse, os, sys, time
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.data.labelme import load_train_gt, key_for
from spkit.data.splits import load_groups, fold_frames
from spkit.eval.kit_metric import evaluate


def aabb(points):
    p = np.asarray(points, np.float32)
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    return [(float(x0), float(y0)), (float(x1), float(y1))]


def marect(points):
    p = np.asarray(points, np.float32)
    q = cv2.boxPoints(cv2.minAreaRect(p))
    return [(float(x), float(y)) for x, y in q]


def dilate(points, frac):
    p = np.asarray(points, np.float32)
    c = p.mean(0)
    return [(float(x), float(y)) for x, y in (c + (p - c) * (1 + frac))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--fold", default="A")
    a = ap.parse_args()
    groups = load_groups(a.groups)
    _, va = fold_frames(groups, a.fold)
    gt = load_train_gt(a.train, frames=va)
    print(f"[oracle] fold {a.fold}: val frames={len(va)} keys={len(gt)}")
    variants = {
        "GT itself": lambda pts: pts,
        "axis-aligned bbox": aabb,
        "min-area rect": marect,
        "GT dilated +3%": lambda pts: dilate(pts, 0.03),
        "GT shrunk -3%": lambda pts: dilate(pts, -0.03),
    }
    for name, fn in variants.items():
        t = time.time()
        pred = {k: [{"label": o["label"], "points": fn(o["points"])} for o in objs] for k, objs in gt.items()}
        r = evaluate(gt, pred)
        pc = " ".join(f"{c}={v['F1']:.4f}" for c, v in r.per_class.items())
        print(f"  {name:20s} F1_TIoU={r.f1_tiou:.4f} | {pc} | {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
