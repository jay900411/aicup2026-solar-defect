#!/usr/bin/env python3
"""用「人工劣化的 GT」模擬偵測框，量化遮罩後處理的效果（B12 的量測）。
劣化：每個 GT 四邊形隨機縮放 (1±s)、平移抖動 j px、以機率 d 漏掉；之後跑 snap_quads，比較前後的 kit 分數。
用法: python -I -X utf8 tools/eval_postprocess.py --train <.../train> --groups <csv> --fold A --mod IR --n 120 --shrink 0.08 --jitter 3 --drop 0.03"""
import argparse, os, sys, random, time
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.data.labelme import load_train_gt, key_for
from spkit.data.splits import load_groups, fold_frames
from spkit.eval.kit_metric import evaluate
from spkit.post.mask_snap import snap_quads


def degrade(pts, rng, shrink, jitter):
    p = np.asarray(pts, np.float32)
    c = p.mean(0)
    s = 1.0 + rng.uniform(-shrink, shrink)
    p = c + (p - c) * s + np.array((rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter)), np.float32)
    if len(p) != 4:
        p = cv2.boxPoints(cv2.minAreaRect(p))
    return p.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--fold", default="A")
    ap.add_argument("--mod", default="IR")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--shrink", type=float, default=0.08)
    ap.add_argument("--jitter", type=float, default=3.0)
    ap.add_argument("--drop", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    groups = load_groups(a.groups)
    _, va = fold_frames(groups, a.fold)
    va = va[:a.n]
    gt = load_train_gt(a.train, frames=va, modalities=(a.mod,))
    before, after = {}, {}
    t = time.time()
    n_added = 0
    for fr in va:
        k = key_for("train", a.mod, fr)
        objs = gt[k]
        img = cv2.imread(os.path.join(a.train, a.mod, "image", fr + ".jpg"), cv2.IMREAD_COLOR)
        dets = [(o["label"], degrade(o["points"], rng, a.shrink, a.jitter)) for o in objs if rng.random() >= a.drop]
        before[k] = [{"label": l, "points": [(float(x), float(y)) for x, y in q]} for l, q in dets]
        quads, src = snap_quads(img, [q for _, q in dets])
        out = []
        for q, s in zip(quads, src):
            label = dets[s][0] if s >= 0 else "solar_panel"
            n_added += s < 0
            out.append({"label": label, "points": [(float(x), float(y)) for x, y in q]})
        after[k] = out
    rb, ra = evaluate(gt, before), evaluate(gt, after)
    print(f"[postprocess] {a.mod} fold {a.fold} n={len(va)} shrink±{a.shrink} jitter±{a.jitter}px drop={a.drop} | added uncovered={n_added} | {time.time() - t:.0f}s")
    for name, r in (("before", rb), ("after ", ra)):
        pc = " ".join(f"{c}={v['F1']:.4f}(R{v['R']:.3f}/P{v['P']:.3f})" for c, v in r.per_class.items() if v["n_gt"] + v["n_pred"] > 0)
        print(f"  {name}: F1_TIoU={r.f1_tiou:.4f} | {pc}")


if __name__ == "__main__":
    main()
