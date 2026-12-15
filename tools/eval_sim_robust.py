#!/usr/bin/env python3
"""偽彩色模擬下的分類器穩健性（只用訓練資料）：同一個跨航次模型，對同一批保留航次的 GT 切片（原生灰階／各種模擬上色往返）分類，
比較熱點 P/R/F1。切片列需逐列對齊（同一個 build_crops GT 模式、同樣 --rect --jitter 與種子）。
用法: python -X utf8 tools/eval_sim_robust.py --weights <gcv 折的 last.pt> --fold B --groups <csv> --crops name1=<dir1> name2=<dir2> ..."""
import argparse, os, sys
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.train_cls import Net, CropDS, load_manifest
from spkit.data.splits import FOLDS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--fold", required=True); ap.add_argument("--groups", required=True)
    ap.add_argument("--crops", nargs="+", required=True); ap.add_argument("--mod", default="IR")
    a = ap.parse_args()
    ck = torch.load(a.weights, map_location="cuda", weights_only=False)
    model = Net(ck["arch"], ck["in_chans"]).cuda(); model.load_state_dict(ck["model"]); model.eval()
    ai = 1 if a.mod == "IR" else 2; anom = "hotspot" if a.mod == "IR" else "crack"
    ref_keys = None
    for spec in a.crops:
        name, d = spec.split("=", 1)
        rows = load_manifest(os.path.join(d, f"manifest_{a.mod}.csv"))
        sel = [r for r in rows if r["group"] in FOLDS[a.fold] and int(r["obj"]) % 2 == 0]
        keys = [(r["key"], r["obj"]) for r in sel]
        if ref_keys is None:
            ref_keys = keys
        assert keys == ref_keys, f"{name}: 切片列與第一組不對齊"
        dl = torch.utils.data.DataLoader(CropDS(os.path.join(d, f"crops_{a.mod}.npy"), sel, a.mod, False, no_context=ck.get("no_context", False)), batch_size=256, shuffle=False, num_workers=2)
        P = []
        with torch.no_grad():
            for x, f, _, _ in dl:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lc, _ = model(x.cuda(), f.cuda())
                P.append(F.softmax(lc.float(), 1)[:, ai].cpu().numpy())
        p = np.concatenate(P); y = np.array([r["label"] == anom for r in sel])
        line = []
        for t in (0.05, 0.1, 0.2, 0.5):
            pr = p >= t; tp = int((pr & y).sum()); fp = int((pr & ~y).sum()); fn = int((~pr & y).sum())
            prec = tp / (tp + fp) if tp + fp else 0; rec = tp / (tp + fn) if tp + fn else 0
            line.append(f"{t}:F{2 * prec * rec / (prec + rec) if prec + rec else 0:.3f}(P{prec:.2f}/R{rec:.2f},fp{fp})")
        print(f"[{name:9s}] fold {a.fold} n={len(sel)} {anom}={int(y.sum())} | " + " ".join(line), flush=True)


if __name__ == "__main__":
    main()
