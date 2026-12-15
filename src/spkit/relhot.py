"""與航次無關的異常分數（relative anomaly）：每片模組的統計量在「同一張影像的其他模組」中做穩健 z 分數，
再用梯度提升樹分類。設計目的：新航次、新場域時不依賴外觀記憶，只看「這片模組跟同一張影像的鄰居比起來是否異常」。
- IR（熱點）：亮度統計（高分位、局部最大、熱區比例、行列剖面範圍＝條狀升溫）。
- EO（裂縫）：紋理統計（拉普拉斯變異、邊緣密度、高頻能量、暗／亮像素比例、梯度）。
用法：
  訓練＋G-CV：python -X utf8 src/spkit/relhot.py fit --crops <derived/crops> --mod IR --groups <csv> --out <models/relhot_IR.pkl>
  推論：      python -X utf8 src/spkit/relhot.py predict --crops <pred crops dir> --mod IR --model <pkl> --out <relhot_ir.json>
"""
from __future__ import annotations
import argparse, collections, csv, json, os, pickle, sys
import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

IR_NAMES = ["p99", "p95", "mean", "median", "p99-med", "box7max-med", "frac>med+25", "frac>med+50", "row_range", "col_range", "std"]
EO_NAMES = ["lap_var", "edge_density", "hf_energy", "dark_frac", "bright_frac", "std", "range", "grad_mean", "p99-med", "med"]


def ir_stats(m: np.ndarray) -> list:
    inner = m[8:-8, 6:-6].astype(np.float32)
    med = float(np.median(inner))
    box = cv2.blur(inner, (7, 7))
    rows = inner.mean(1); cols = inner.mean(0)
    return [float(np.percentile(inner, 99)), float(np.percentile(inner, 95)), float(inner.mean()), med,
            float(np.percentile(inner, 99)) - med, float(box.max()) - med, float((inner > med + 25).mean()), float((inner > med + 50).mean()),
            float(rows.max() - rows.min()), float(cols.max() - cols.min()), float(inner.std())]


def eo_stats(m: np.ndarray) -> list:
    g = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY) if m.ndim == 3 else m
    inner = g[8:-8, 6:-6]
    f = inner.astype(np.float32)
    med = float(np.median(f))
    lap = cv2.Laplacian(f, cv2.CV_32F)
    edges = cv2.Canny(inner, 40, 120)
    hf = f - cv2.GaussianBlur(f, (0, 0), 2.0)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0); gy = cv2.Sobel(f, cv2.CV_32F, 0, 1)
    return [float(lap.var()), float((edges > 0).mean()), float((hf ** 2).mean()), float((f < med - 30).mean()), float((f > med + 30).mean()),
            float(f.std()), float(np.percentile(f, 98) - np.percentile(f, 2)), float(np.sqrt(gx ** 2 + gy ** 2).mean()), float(np.percentile(f, 99)) - med, med]


def features(rows, arr, mod, zonly=True):
    stat = ir_stats if mod == "IR" else eo_stats
    S = np.array([stat(arr[int(r["idx"]), 0]) for r in rows], np.float32)
    Z = np.zeros_like(S)
    by_key = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_key[r["key"]].append(i)
    for k, idx in by_key.items():
        idx = np.array(idx)
        if len(idx) < 3:
            continue
        X = S[idx]; med = np.median(X, 0); mad = np.median(np.abs(X - med), 0) * 1.4826 + 1e-3
        Z[idx] = np.clip((X - med) / mad, -50, 50)
    n_img = np.array([len(by_key[r["key"]]) for r in rows], np.float32)[:, None]
    if zonly:  # 只用影像內相對量：決策邊界以 z 為單位，跨航次不漂移
        return np.concatenate([Z, np.log1p(n_img)], 1)
    return np.concatenate([Z, S / 50.0, np.log1p(n_img)], 1)


def load(crops, mod):
    rows = list(csv.DictReader(open(os.path.join(crops, f"manifest_{mod}.csv"), encoding="utf-8")))
    arr = np.load(os.path.join(crops, f"crops_{mod}.npy"), mmap_mode="r")
    return rows, arr


def make_model(kind="gbm"):
    if kind == "logreg":
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", C=0.5))
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                          class_weight="balanced", random_state=0)


def topk_mask(p, keys, k):
    """每張影像只保留分數最高的 k 個，其餘歸零。"""
    out = np.zeros_like(p)
    by = collections.defaultdict(list)
    for i, kk in enumerate(keys):
        by[kk].append(i)
    for kk, idx in by.items():
        idx = np.array(idx); top = idx[np.argsort(-p[idx])[:k]]
        out[top] = p[top]
    return out


def prf(p, y, thr):
    pr = p >= thr; tp = int((pr & y).sum()); fp = int((pr & ~y).sum()); fn = int((~pr & y).sum())
    P = tp / (tp + fp) if tp + fp else 0.0; R = tp / (tp + fn) if tp + fn else 0.0
    return P, R, (2 * P * R / (P + R) if P + R else 0.0), tp, fp, fn


def cmd_fit(a):
    from spkit.data.splits import FOLDS
    from sklearn.metrics import roc_auc_score
    rows, arr = load(a.crops, a.mod)
    if getattr(a, "every", 1) > 1:
        rows = [r for r in rows if int(r["obj"]) % a.every == 0]
    anomaly = "hotspot" if a.mod == "IR" else "crack"
    X = features(rows, arr, a.mod, not a.with_raw); y = np.array([r["label"] == anomaly for r in rows]); grp = np.array([r["group"] for r in rows])
    thrs = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95)
    keys = np.array([r["key"] for r in rows])
    agg = collections.defaultdict(list)
    for fold, vg in FOLDS.items():
        te = np.isin(grp, vg)
        if y[te].sum() == 0:
            print(f" fold {fold}: no {anomaly} in held-out groups, skipped"); continue
        clf = make_model(a.model_type).fit(X[~te], y[~te]); p = clf.predict_proba(X[te])[:, 1]
        print(f" fold {fold} (held-out {','.join(vg[:3])}{'…' if len(vg) > 3 else ''}; {anomaly} {int(y[te].sum())}/{int(te.sum())}): AUC {roc_auc_score(y[te], p):.3f}", flush=True)
        for k in (0, 1, 2):
            pk = topk_mask(p, keys[te], k) if k else p
            line = []
            for t in thrs:
                P, R, F, tp, fp, fn = prf(pk, y[te], t); agg[(k, t)].append(F); line.append(f"{t}:P{P:.2f}/R{R:.2f}/F{F:.2f}")
            print(f"    top-{k if k else 'all'}: " + " ".join(line), flush=True)
    best = None
    if agg:
        best = max(agg, key=lambda kt: np.mean(agg[kt]))
        print(" G-CV mean F1: " + " ".join(f"k{k}/t{t}:{np.mean(v):.3f}" for (k, t), v in sorted(agg.items())) + f" → best top-{best[0]} thr {best[1]}")
    clf = make_model(a.model_type).fit(X, y)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    pickle.dump({"model": clf, "mod": a.mod, "names": IR_NAMES if a.mod == "IR" else EO_NAMES, "best": best, "zonly": not a.with_raw, "model_type": a.model_type, "every": getattr(a, "every", 1)}, open(a.out, "wb"))
    print("[out]", a.out)


def cmd_predict(a):
    rows, arr = load(a.crops, a.mod)
    m = pickle.load(open(a.model, "rb"))
    p = m["model"].predict_proba(features(rows, arr, a.mod, m.get("zonly", True)))[:, 1]
    out = collections.defaultdict(list)
    for r, v in zip(rows, p):
        out[r["key"]].append({"obj": int(r["obj"]), "p_rel": round(float(v), 5)})
    json.dump(out, open(a.out, "w", encoding="utf-8"))
    print(f"[relhot] {a.out} images={len(out)} objects={len(rows)} p>=0.9: {int((p >= 0.9).sum())} p>=0.5: {int((p >= 0.5).sum())}")


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit"); f.add_argument("--crops", required=True); f.add_argument("--mod", required=True); f.add_argument("--groups", required=True); f.add_argument("--out", required=True); f.add_argument("--with-raw", action="store_true"); f.add_argument("--model-type", default="gbm", choices=("gbm", "logreg")); f.add_argument("--every", type=int, default=1, help="GT 切片每個物件的變體數；2＝只用原圖（obj %% 2 == 0），與測試時無重複框一致")
    p = sub.add_parser("predict"); p.add_argument("--crops", required=True); p.add_argument("--mod", required=True); p.add_argument("--model", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args()
    cmd_fit(a) if a.cmd == "fit" else cmd_predict(a)


if __name__ == "__main__":
    main()
