#!/usr/bin/env python3
"""跨航次逐 epoch × 門檻挑選（只用訓練資料）：讀 runs/gcv/<tag>/<MOD>_<fold>/val_probs_cls_ep{N}.npy，
對每個 (epoch, 門檻) 加總各折 TP/FP/FN 算合併 F1，並列出各折 F1，供決定最終模型的 epoch 數與門檻。
用法: python -X utf8 tools/pick_epoch_thr.py --root <vision 根> --tags gcv_ir_noctx_ep,gcv_ir_norm_ep --mod IR [--folds A,B,C]"""
import argparse, json, os
import numpy as np

THRS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)


def counts(p, y, t):
    pr = p >= t
    return int((pr & y).sum()), int((pr & ~y).sum()), int((~pr & y).sum())


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--tags", required=True); ap.add_argument("--mod", default="IR"); ap.add_argument("--folds", default="A,B,C")
    a = ap.parse_args()
    k = 1 if a.mod == "IR" else 2; anom = "hotspot" if a.mod == "IR" else "crack"
    for tag in a.tags.split(","):
        data = {}
        for fold in a.folds.split(","):
            d = os.path.join(a.root, "runs", "gcv", tag, f"{a.mod}_{fold}")
            if not os.path.exists(os.path.join(d, "val_rows.json")):
                continue
            rows = json.load(open(os.path.join(d, "val_rows.json"), encoding="utf-8"))["rows"]
            y = np.array([r["label"] == anom for r in rows])
            eps = sorted(int(f[len("val_probs_cls_ep"):-4]) for f in os.listdir(d) if f.startswith("val_probs_cls_ep"))
            data[fold] = (y, {e: np.load(os.path.join(d, f"val_probs_cls_ep{e}.npy"))[:, k] for e in eps})
        if not data:
            print(tag, "no data"); continue
        common = sorted(set.intersection(*[set(v[1]) for v in data.values()]))
        print(f"===== {tag} {a.mod} folds {list(data)} epochs {common} =====")
        best = (-1, None)
        for e in common:
            line = []
            for t in THRS:
                tot = np.zeros(3, int); per = []
                for fold, (y, P) in data.items():
                    c = np.array(counts(P[e], y, t)); tot += c; per.append(f1(*c))
                F = f1(*tot); line.append(f"{t}:{F:.3f}[" + "/".join(f"{x:.2f}" for x in per) + "]")
                if F > best[0]:
                    best = (F, (e, t, tot.tolist(), per))
            print(f" ep{e:2d} " + " ".join(line))
        F, (e, t, tot, per) = best
        print(f" BEST pooled F1 {F:.3f} at ep{e} thr {t} (tp,fp,fn)={tot} per-fold F1={[round(x, 3) for x in per]}")


if __name__ == "__main__":
    main()
