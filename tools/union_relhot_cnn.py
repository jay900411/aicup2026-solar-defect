#!/usr/bin/env python3
"""跨航次熱點：CNN（逐 epoch 驗證機率）與 relhot（影像內 z 分數＋邏輯迴歸＋每張影像 top-1）的單獨與聯集表現。
relhot 每折只用訓練航次擬合；與 CNN 的驗證列以 (key, obj) 對齊。只用訓練資料，不碰測試集。
用法: python -X utf8 tools/union_relhot_cnn.py --root <vision 根> --tag gcv_ir_noctx_ep --epochs 6,12 [--folds A,B,C]"""
import argparse, collections, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.relhot import features, load, make_model, topk_mask
from spkit.data.splits import FOLDS


def f1c(pred, y):
    tp = int((pred & y).sum()); fp = int((pred & ~y).sum()); fn = int((~pred & y).sum())
    return np.array([tp, fp, fn])


def F(c):
    return 2 * c[0] / (2 * c[0] + c[1] + c[2]) if c[0] else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--epochs", default="6,12"); ap.add_argument("--folds", default="A,B,C")
    ap.add_argument("--every", type=int, default=2, help="GT 切片每個物件的變體數（原圖＋抖動）；只取原圖（obj %% every == 0），與測試時無重複框一致。1＝全部")
    a = ap.parse_args()
    crops = os.path.join(a.root, "data", "derived", "crops_rect")
    rows, arr = load(crops, "IR")
    rows = [r for r in rows if int(r["obj"]) % a.every == 0]
    X = features(rows, arr, "IR", True)
    y_all = np.array([r["label"] == "hotspot" for r in rows]); grp = np.array([r["group"] for r in rows])
    index = {(r["key"], str(r["obj"])): i for i, r in enumerate(rows)}
    eps = [int(e) for e in a.epochs.split(",")]
    T_CNN = (0.02, 0.05, 0.1, 0.2, 0.5); T_REL = (0.3, 0.5, 0.7, 0.9, 0.95)
    pooled = collections.defaultdict(lambda: np.zeros(3, int)); per = collections.defaultdict(dict)
    for fold in a.folds.split(","):
        d = os.path.join(a.root, "runs", "gcv", a.tag, f"IR_{fold}")
        vr = json.load(open(os.path.join(d, "val_rows.json"), encoding="utf-8"))["rows"]
        keep = np.array([(r["key"], str(r["obj"])) in index for r in vr])
        vi = np.array([index[(r["key"], str(r["obj"]))] for r, k in zip(vr, keep) if k]); y = y_all[vi]
        tr = ~np.isin(grp, FOLDS[fold])
        clf = make_model("logreg").fit(X[tr], y_all[tr])
        praw = clf.predict_proba(X[vi])[:, 1]; vkeys = np.array([rows[i]["key"] for i in vi])
        prel = topk_mask(praw, vkeys, 1)
        # 過濾用：同影像第 1 名與第 2 名的差距、第 1 名的局部最高溫 z（box7max-med）
        gap = np.zeros_like(praw); by = collections.defaultdict(list)
        for j, kk in enumerate(vkeys): by[kk].append(j)
        for kk, idx in by.items():
            idx = np.array(idx); srt = np.sort(praw[idx])[::-1]
            gap[idx] = srt[0] - (srt[1] if len(srt) > 1 else 0.0)
        zbox = X[vi][:, 5]
        for e in eps:
            pc = np.load(os.path.join(d, f"val_probs_cls_ep{e}.npy"))[:, 1][keep]
            for t in T_CNN:
                c = f1c(pc >= t, y); pooled[("cnn", e, t, None)] += c; per[("cnn", e, t, None)][fold] = F(c)
                for r in T_REL:
                    c = f1c((pc >= t) | (prel >= r), y); pooled[("union", e, t, r)] += c; per[("union", e, t, r)][fold] = F(c)
                    for g in (0.2, 0.4, 0.6):
                        k_ = ("union_gap", e, t, (r, g)); c = f1c((pc >= t) | ((prel >= r) & (gap >= g)), y); pooled[k_] += c; per[k_][fold] = F(c)
                    for zt in (4.0, 8.0, 12.0, 20.0):
                        k_ = ("union_z", e, t, (r, zt)); c = f1c((pc >= t) | ((prel >= r) & (zbox >= zt)), y); pooled[k_] += c; per[k_][fold] = F(c)
                    for ts in (0.001, 0.003, 0.01):
                        k_ = ("union_soft", e, t, (r, ts)); c = f1c((pc >= t) | ((prel >= r) & (pc >= ts)), y); pooled[k_] += c; per[k_][fold] = F(c)
        for r in T_REL:
            c = f1c(prel >= r, y); pooled[("relhot", None, None, r)] += c; per[("relhot", None, None, r)][fold] = F(c)
        print(f"fold {fold}: val {len(vi)} hotspots {int(y.sum())}", flush=True)
    def show(kind, n=8):
        items = sorted(((F(c), k, c) for k, c in pooled.items() if k[0] == kind), key=lambda x: -x[0])[:n]
        print(f"== {kind} (pooled F1, per-fold F1, tp/fp/fn) ==")
        for f, k, c in items:
            print(f"  {f:.3f} ep{k[1]} t_cnn {k[2]} t_rel {k[3]} | " + " ".join(f"{fo}:{v:.2f}" for fo, v in per[k].items()) + f" | {c.tolist()}")
    show("cnn", 5); show("relhot", 5)
    for kind in ("union", "union_gap", "union_z", "union_soft"):
        show(kind, 5)
    print("== 依各折 F1 平均排序（對不同航次類型較穩健）==")
    items = sorted(((np.mean(list(per[k].values())), k) for k in pooled), key=lambda x: -x[0])[:10]
    for m, k in items:
        print(f"  mean {m:.3f} pooled {F(pooled[k]):.3f} {k} | " + " ".join(f"{fo}:{v:.2f}" for fo, v in per[k].items()) + f" | {pooled[k].tolist()}")


if __name__ == "__main__":
    main()
