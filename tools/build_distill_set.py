#!/usr/bin/env python3
"""VLM 當老師的蒸餾訓練集（2026-11-17，experiments.md 同日）：訓練切片（例如 crops_rect）＋段 0 測試切片，
段 0 每片以 8B VLM 的熱點機率 s 當軟標籤（兩列：熱點 w=s×k、正常 w=(1−s)×k，共用一份陣列，見 spkit.distill）。
不含任何排行榜資訊；輸出已存在就拒絕。
用法: python -X utf8 tools/build_distill_set.py --base <ROOT>/data/derived/crops_rect --extra <ROOT>/runs/submit/v5c/crops_ir \\
        --vlm <vlm_ir_full_out.json> --frames-json <ROOT>/runs/selftrain_seg0_r2/summary.json --out <ROOT>/data/derived/crops_rect_distill_vlm [--k 1.0]"""
import argparse, csv, hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.distill import merge_distill_rows  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--extra", required=True); ap.add_argument("--vlm", required=True)
    ap.add_argument("--frames-json", required=True, help="含 fold_of_frame 的 JSON；只用其中的影格（段 0）")
    ap.add_argument("--out", required=True); ap.add_argument("--mod", default="IR"); ap.add_argument("--k", type=float, default=1.0)
    ap.add_argument("--fold-file", default="", help="交叉擬合：{影像鍵: 折}（例如 seg0_folds_spectral4.json）；給了就排除 --holdout 的折")
    ap.add_argument("--holdout", default="", help="逗號分隔的保留折（例如 2,3）")
    ap.add_argument("--clusters", default="", help="重拍群集 JSON（seg0_clusters_r08.json）；和保留折同一實體模組的觀測一併清掉")
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"output exists, refusing to overwrite: {a.out}")
    with open(os.path.join(a.base, f"manifest_{a.mod}.csv"), encoding="utf-8") as f:
        base_rows = list(csv.DictReader(f))
    with open(os.path.join(a.extra, f"manifest_{a.mod}.csv"), encoding="utf-8") as f:
        extra_rows = list(csv.DictReader(f))
    frames = set(json.load(open(a.frames_json, encoding="utf-8"))["fold_of_frame"])
    vs = json.load(open(a.vlm, encoding="utf-8"))["scores"]
    scores = {(k, i): float(p) for k, ps in vs.items() if k in frames for i, p in enumerate(ps)}
    base_arr = np.load(os.path.join(a.base, f"crops_{a.mod}.npy"), mmap_mode="r")
    extra_arr = np.load(os.path.join(a.extra, f"crops_{a.mod}.npy"), mmap_mode="r")
    if len(base_rows) != base_arr.shape[0]:
        raise SystemExit(f"base manifest rows {len(base_rows)} != array rows {base_arr.shape[0]}")
    cand = [r for r in extra_rows if r["key"] in frames]
    if a.fold_file:
        from spkit.distill import select_extra_rows
        fold_of = {k: int(v) for k, v in json.load(open(a.fold_file, encoding="utf-8")).items()}
        clusters = json.load(open(a.clusters, encoding="utf-8"))["clusters"] if a.clusters else []
        hold = {int(x) for x in a.holdout.split(",") if x.strip()}
        if not hold:
            raise SystemExit("--fold-file needs --holdout")
        n0 = len(cand)
        cand = select_extra_rows(cand, fold_of, hold, clusters)
        print(f"[distill] cross-fit: holdout folds {sorted(hold)}, seg0 rows {n0} -> {len(cand)} for training")
    rows, src_idx = merge_distill_rows(base_rows, base_arr.shape[0], cand, scores, k=a.k)
    os.makedirs(a.out)
    out_arr = np.lib.format.open_memmap(os.path.join(a.out, f"crops_{a.mod}.npy"), mode="w+", dtype=np.uint8,
                                        shape=(base_arr.shape[0] + len(src_idx),) + base_arr.shape[1:])
    n_base = base_arr.shape[0]
    for s in range(0, n_base, 4096):
        e = min(s + 4096, n_base)  # 輸出比 base 長，切片上限要截到 base 的列數
        out_arr[s:e] = base_arr[s:e]
    for j, i in enumerate(src_idx):
        out_arr[n_base + j] = extra_arr[i]
    out_arr.flush()
    del out_arr, base_arr, extra_arr  # Windows：關掉 memmap，檔案才能被其他程式移動或刪除
    fields = list(base_rows[0].keys()) + (["w"] if "w" not in base_rows[0] else [])
    mpath = os.path.join(a.out, f"manifest_{a.mod}.csv")
    with open(mpath, "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wr.writeheader(); wr.writerows(rows)
    md5 = hashlib.md5(open(mpath, "rb").read()).hexdigest()
    s_all = [scores[(r["key"], int(r["obj"]))] for r in extra_rows if (r["key"], int(r["obj"])) in scores and r["key"] in frames]
    print(f"[distill] base {n_base} + seg0 crops {len(src_idx)} (rows {len(rows)}), sum s {sum(s_all):.1f}, k {a.k}, manifest md5 {md5}, out {a.out}")


if __name__ == "__main__":
    main()
