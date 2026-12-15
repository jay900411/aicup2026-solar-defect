#!/usr/bin/env python3
"""VLM 零樣本分數的門檻表（全列、跨航次 FOLDS）：各門檻下 A／C 折的 TP/FP/FN、B 折誤報、三折合併 F1，以及無裂縫航次的誤報率。
用法: python -X utf8 tools/vlm_thr.py --dir <runs/vlm_probe/EO_full> [--mod EO]"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.data.splits import FOLDS


def fold_of(g):
    for f, gs in FOLDS.items():
        if g in gs:
            return f


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--mod", default="EO")
    a = ap.parse_args()
    rows = json.load(open(os.path.join(a.dir, "rows_zeroshot.json"), encoding="utf-8")); s = np.load(os.path.join(a.dir, "zs.npy"))
    anom = "crack" if a.mod == "EO" else "hotspot"
    y = np.array([r["label"] == anom for r in rows]); f = np.array([fold_of(r["group"]) for r in rows])
    print(f"rows {len(rows)} {anom} {int(y.sum())} | per fold n: " + " ".join(f"{k}:{int((f == k).sum())}/{int((y & (f == k)).sum())}" for k in "ABC"))
    print("thr   | A tp/fp/fn  F1   | C tp/fp/fn  F1   | B fp (rate)     | pooled F1 | all-normal FP rate")
    for t in (0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5):
        pr = s >= t; tot = np.zeros(3, int); parts = []
        for k in "AC":
            m = f == k; tp = int((pr & y & m).sum()); fp = int((pr & ~y & m).sum()); fn = int((~pr & y & m).sum()); tot += [tp, fp, fn]
            parts.append(f"{tp:3d}/{fp:4d}/{fn:3d} {2 * tp / max(2 * tp + fp + fn, 1):.3f}")
        mb = f == "B"; fpb = int((pr & mb).sum()); tot[1] += fpb
        pooled = 2 * tot[0] / max(2 * tot[0] + tot[1] + tot[2], 1)
        print(f"{t:<5} | {parts[0]} | {parts[1]} | {fpb:4d} ({fpb / max(mb.sum(), 1):.4%}) | {pooled:.3f}     | {(pr & ~y).sum() / max((~y).sum(), 1):.4%}")


if __name__ == "__main__":
    main()
