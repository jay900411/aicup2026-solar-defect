#!/usr/bin/env python3
"""手工特徵的熱點／裂縫分類對照（跨群組泛化檢查）：從切片算尺度無關的統計特徵，用梯度提升樹訓練，群組保留驗證。
用法: python -X utf8 tools/feature_baseline.py --crops <dir> --mod IR --groups <csv> --fold A [--protocol group|within]"""
import argparse, csv, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.data.splits import load_groups, fold_frames, within_group_split


def feats(mod_img, ctx_img, row, mod_is_ir=True):
    m = mod_img.astype(np.float32)
    med = np.median(m)
    inner = m[8:-8, 6:-6]
    p = np.percentile(inner, (5, 25, 50, 75, 95, 99))
    box = cv2.blur(inner, (7, 7))
    box_max = box.max() - med
    hot_frac = float((inner > med + 25).mean()), float((inner > med + 50).mean())
    # 行列剖面（整串／條狀升溫）
    rows_mean = inner.mean(1); cols_mean = inner.mean(0)
    row_range = rows_mean.max() - rows_mean.min(); col_range = cols_mean.max() - cols_mean.min()
    c = ctx_img.astype(np.float32)
    nb = c[c > 8]
    ctx_med = np.median(nb) if nb.size else med
    return [p[5] - med, p[4] - med, p[4] - p[1], box_max, hot_frac[0], hot_frac[1], row_range, col_range, inner.std(),
            med - ctx_med, p[4] - ctx_med, float(row["rel_mean"]), float(row["rel_p95"]), float(row["intra_max"]), (float(row["eo_crack_count"]) if mod_is_ir else 0.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True); ap.add_argument("--mod", default="IR"); ap.add_argument("--groups", required=True)
    ap.add_argument("--fold", default="A"); ap.add_argument("--protocol", default="group")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(a.crops, f"manifest_{a.mod}.csv"), encoding="utf-8")))
    arr = np.load(os.path.join(a.crops, f"crops_{a.mod}.npy"), mmap_mode="r")
    g = load_groups(a.groups)
    tr, va = fold_frames(g, a.fold) if a.protocol == "group" else within_group_split(g)
    trs, vas = set(tr), set(va)
    X, y, split = [], [], []
    anomaly = "hotspot" if a.mod == "IR" else "crack"
    for r in rows:
        if r["frame"] not in trs and r["frame"] not in vas:
            continue
        i = int(r["idx"])
        m, c = arr[i, 0], arr[i, 1]
        if a.mod == "EO":
            m, c = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY), cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
        X.append(feats(m, c, r, a.mod == "IR")); y.append(1 if r["label"] == anomaly else 0); split.append(r["frame"] in trs)
    X, y, split = np.array(X, np.float32), np.array(y), np.array(split)
    from sklearn.ensemble import HistGradientBoostingClassifier
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=0)
    clf.fit(X[split], y[split])
    p = clf.predict_proba(X[~split])[:, 1]
    yv = y[~split]
    print(f"[feature-baseline] {a.mod} {a.protocol} fold {a.fold}: train={split.sum()} val={(~split).sum()} val_pos={yv.sum()}")
    for thr in (0.2, 0.3, 0.5, 0.7, 0.8, 0.9):
        pr = p >= thr; tp = int((pr & (yv == 1)).sum()); fp = int((pr & (yv == 0)).sum()); fn = int((~pr & (yv == 1)).sum())
        P = tp / (tp + fp) if tp + fp else 0; R = tp / (tp + fn) if tp + fn else 0; F = 2 * P * R / (P + R) if P + R else 0
        print(f"  thr={thr:.1f} P={P:.3f} R={R:.3f} F1={F:.3f} (tp{tp} fp{fp} fn{fn})")
    imp = getattr(clf, "feature_importances_", None)
    names = ["p99-med", "p95-med", "p95-p25", "box7max-med", "frac>med+25", "frac>med+50", "row_range", "col_range", "std", "med-ctx", "p95-ctx", "rel_mean", "rel_p95", "intra_max", "eo_crack"]
    from sklearn.inspection import permutation_importance
    pi = permutation_importance(clf, X[~split], yv, n_repeats=3, random_state=0, scoring="average_precision")
    order = np.argsort(-pi.importances_mean)
    print("  permutation importance (AP):", ", ".join(f"{names[i]}={pi.importances_mean[i]:.3f}" for i in order[:8]))


if __name__ == "__main__":
    main()
