#!/usr/bin/env python3
"""與航次無關的熱點訊號：每片模組的熱統計在「同一張影像的其他模組」中做穩健 z 分數（中位數／MAD），
看 (1) 各群組的 AUC；(2) 有熱點的影像中，z 最高的模組是否就是熱點（top-1 命中率）；(3) 群組保留折的邏輯迴歸 P/R/F1。
只用 GT 多邊形切片（crops/manifest_IR.csv 與 crops_IR.npy），CPU 即可。
用法: python -X utf8 tools/relative_hotness.py --crops <derived/crops> --groups <csv>"""
import argparse, collections, csv, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.data.splits import FOLDS


def module_stats(m):
    """m：模組切片（灰階，H×W）。回傳亮度統計；邊框 6 px 排除。"""
    inner = m[8:-8, 6:-6].astype(np.float32)
    med = np.median(inner)
    return [float(np.percentile(inner, 99)), float(np.percentile(inner, 95)), float(inner.mean()), float(med),
            float(np.percentile(inner, 99) - med), float((inner > med + 25).mean())]


NAMES = ["p99", "p95", "mean", "median", "p99-med", "frac>med+25"]


def auc(score, y):
    order = np.argsort(score); y = y[order]; n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = np.arange(1, len(y) + 1)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--crops", required=True); ap.add_argument("--groups", required=True)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(a.crops, "manifest_IR.csv"), encoding="utf-8")))
    arr = np.load(os.path.join(a.crops, "crops_IR.npy"), mmap_mode="r")
    S = np.array([module_stats(arr[int(r["idx"]), 0]) for r in rows], np.float32)
    y = np.array([r["label"] == "hotspot" for r in rows]); grp = np.array([r["group"] for r in rows]); key = np.array([r["key"] for r in rows])
    # 影像內穩健 z 分數
    Z = np.zeros_like(S)
    by_key = collections.defaultdict(list)
    for i, k in enumerate(key):
        by_key[k].append(i)
    for k, idx in by_key.items():
        idx = np.array(idx); X = S[idx]
        med = np.median(X, 0); mad = np.median(np.abs(X - med), 0) * 1.4826 + 1e-3
        if len(idx) < 3:
            Z[idx] = 0.0
        else:
            Z[idx] = (X - med) / mad
    print("AUC per group（raw / within-image z）:")
    for g in sorted(set(grp)):
        m = grp == g
        if y[m].sum() == 0:
            continue
        print(f" {g} (hot {int(y[m].sum())}/{int(m.sum())}): " + "  ".join(f"{n}: {auc(S[m, j], y[m]):.2f}/{auc(Z[m, j], y[m]):.2f}" for j, n in enumerate(NAMES)))
    # top-1 命中：有熱點的影像中，z(p99-med) 最大者是否為熱點
    for j in (0, 4):
        hit = collections.Counter(); tot = collections.Counter()
        for k, idx in by_key.items():
            idx = np.array(idx)
            if not y[idx].any():
                continue
            g = grp[idx[0]]; tot[g] += 1; hit[g] += int(y[idx[np.argmax(Z[idx, j])]])
        print(f" top-1 by z({NAMES[j]}):", {g: f"{hit[g]}/{tot[g]}" for g in sorted(tot)})
    # 群組保留折：邏輯迴歸（z 分數＋原始）
    from sklearn.linear_model import LogisticRegression
    X = np.concatenate([Z, S / 50.0], 1)
    for fold, vg in FOLDS.items():
        te = np.isin(grp, vg); tr = ~te
        if y[te].sum() == 0:
            continue
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5).fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        out = []
        for thr in (0.5, 0.8, 0.9, 0.95, 0.98):
            pr = p >= thr; tp = int((pr & y[te]).sum()); fp = int((pr & ~y[te]).sum()); fn = int((~pr & y[te]).sum())
            P = tp / (tp + fp) if tp + fp else 0; R = tp / (tp + fn) if tp + fn else 0; F = 2 * P * R / (P + R) if P + R else 0
            out.append(f"thr{thr}:P{P:.2f}/R{R:.2f}/F{F:.2f}")
        print(f" fold {fold} (held-out {vg[:3]}…, hot {int(y[te].sum())}): AUC {auc(p, y[te]):.3f} | " + " ".join(out))


if __name__ == "__main__":
    main()
