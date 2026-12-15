#!/usr/bin/env python3
"""把 relhot（影像內相對異常）分數併進分類器輸出：每張影像取 p_rel 最高的 k 個且 ≥ thr_rel 的模組視為異常候選，
新的異常機率 = max(p_cnn, 1.0 若候選否則 0)（mode=or），或只用 relhot（mode=rel）。成因機率 p_cat 保留 CNN 的。
用法: python -X utf8 tools/merge_relhot.py --cls <cls_ir.json> --rel <relhot_ir.json> --mod IR --k 2 --thr 0.3 --mode or --out <cls_ir_merged.json>"""
import argparse, json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True); ap.add_argument("--rel", required=True); ap.add_argument("--mod", required=True)
    ap.add_argument("--k", type=int, default=2); ap.add_argument("--thr", type=float, default=0.3); ap.add_argument("--mode", default="or", choices=("or", "rel"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ai = 1 if a.mod == "IR" else 2
    cls = json.load(open(a.cls, encoding="utf-8")); rel = json.load(open(a.rel, encoding="utf-8"))
    n_cnn = n_rel = n_both = n_out = 0
    for k, objs in cls.items():
        rp = {int(o["obj"]): o["p_rel"] for o in rel.get(k, [])}
        top = sorted(rp, key=lambda i: -rp[i])[:a.k]
        cand = {i for i in top if rp[i] >= a.thr}
        for o in objs:
            i = int(o["obj"]); pc = o["p_cls"][ai]; r = 1.0 if i in cand else 0.0
            n_cnn += pc >= 0.5; n_rel += r >= 0.5; n_both += (pc >= 0.5) and (r >= 0.5)
            new = max(pc, r) if a.mode == "or" else r
            p = list(o["p_cls"]); p[ai] = new; p[0] = 1.0 - new if new >= 0.5 else max(p[0], 1.0 - new)
            o["p_cls"] = p; n_out += new >= 0.5
    json.dump(cls, open(a.out, "w", encoding="utf-8"))
    print(f"[merge] {a.mod} mode={a.mode} k={a.k} thr={a.thr}: cnn={n_cnn} rel={n_rel} both={n_both} → anomalies={n_out} | {a.out}")


if __name__ == "__main__":
    main()
