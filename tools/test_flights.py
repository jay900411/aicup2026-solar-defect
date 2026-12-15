#!/usr/bin/env python3
"""把測試影格分成「航次」：用 CNN 特徵的相似度建圖（相似度 > 門檻相連），連通元件 = 一段連續拍攝；
列出每段的影格數、最近的訓練群組與相似度分布、該段的影格編號範圍。輸入 test_train_similarity 的嵌入會重算。
用法: python -X utf8 tools/test_flights.py --root <vision 根> --mod EO [--thr 0.96]
產生測試集分段檔（全隊用的「段 0、段 1…」都是這份）：
  python -X utf8 tools/test_flights.py --root <ROOT> --mod EO --thr 0.96 --probe-ir <ROOT>/runs/submit/v5c/cls_ir.json --out <ROOT>/runs/explore/test_segments.json
  2026-11-17 用這個指令重產到新路徑，138 段、每張影格的分段編號和 runs/explore/test_segments.json 逐一相同（repo 裡另存一份 docs/ops/test_segments.json）。
  注意：--out 已存在時會直接覆寫，重產請先寫到新路徑再比對。hot_frames 欄位只是摘要，依 --probe-ir 給的分類結果而變，分段本身不受影響。"""
import argparse, collections, json, os, sys
import numpy as np, cv2, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_train_similarity import embed
from spkit.data.splits import load_groups


def components(S, thr):
    n = len(S); parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    ii, jj = np.where(np.triu(S > thr, 1))
    for i, j in zip(ii, jj):
        a, b = find(i), find(j)
        if a != b:
            parent[a] = b
    comp = collections.defaultdict(list)
    for i in range(n):
        comp[find(i)].append(i)
    return sorted(comp.values(), key=len, reverse=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--mod", default="EO"); ap.add_argument("--thr", type=float, default=0.96)
    ap.add_argument("--probe-ir", default=None, help="測試 IR 分類結果 json（cls_ir.json），統計各段有熱點的影格比例")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import timm
    R = a.root
    tr_dir = os.path.join(R, "data", "train", "9_16_train_set", "train", a.mod, "image")
    te_dir = os.path.join(R, "data", "test", "9_30_test_set", "test", a.mod, "image")
    groups = load_groups(os.path.join(R, "data", "supplement", "SolarDefectDataset_supplement", "train_groups.csv"))
    tr = sorted(os.path.splitext(f)[0] for f in os.listdir(tr_dir) if f.endswith(".jpg"))
    te = sorted(os.path.splitext(f)[0] for f in os.listdir(te_dir) if f.endswith(".jpg"))
    model = timm.create_model("convnext_tiny", pretrained=True, num_classes=0).cuda().eval()
    Ftr = embed([os.path.join(tr_dir, f + ".jpg") for f in tr], model, a.mod == "IR")
    Fte = embed([os.path.join(te_dir, f + ".jpg") for f in te], model, a.mod == "IR")
    g = np.array([groups[f] for f in tr])
    # 訓練群組自己用同樣門檻分段，看群組 = 幾段
    Str = Ftr @ Ftr.T
    tr_comps = components(Str, a.thr)
    print(f"[train] thr={a.thr}: {len(tr_comps)} segments; groups→segments:",
          dict(sorted(collections.Counter(collections.Counter(g[c].tolist()).most_common(1)[0][0] for c in tr_comps).items())))
    Ste = Fte @ Fte.T
    comps = components(Ste, a.thr)
    St = Fte @ Ftr.T
    print(f"[test] thr={a.thr}: {len(comps)} segments (sizes: {[len(c) for c in comps[:25]]}{' ...' if len(comps) > 25 else ''})")
    hot = {}
    colored = {}
    if a.probe_ir:
        from spkit.data.ironbow import is_colored
        cls = json.load(open(a.probe_ir, encoding="utf-8"))
        for k, objs in cls.items():
            hot[os.path.splitext(os.path.basename(k))[0]] = sum(1 for o in objs if o["p_cls"][1] >= 0.5)
        ir_dir = os.path.join(R, "data", "test", "9_30_test_set", "test", "IR", "image")
        for f in te:
            colored[f] = is_colored(cv2.imread(os.path.join(ir_dir, f + ".jpg"), cv2.IMREAD_COLOR))
    # 訓練群組的熱點影格比例（參考）
    tr_ir_lab = os.path.join(R, "data", "train", "9_16_train_set", "train", "IR", "label")
    g_hot = collections.Counter(); g_n = collections.Counter()
    for f in tr:
        j = json.load(open(os.path.join(tr_ir_lab, f + ".json"), encoding="utf-8"))
        g_n[groups[f]] += 1; g_hot[groups[f]] += any(s["label"] == "hotspot" for s in j["shapes"])
    print(" train hotspot-frame rate by group:", {k: f"{g_hot[k]}/{g_n[k]}" for k in sorted(g_n)})
    print(" seg  size  nn_group(votes)            nn_sim p50/max  colored  hot_frames  frame range")
    seg_out = []
    for k, c in enumerate(comps):
        nn = St[c].argmax(1); sims = St[c].max(1)
        votes = collections.Counter(g[nn].tolist()).most_common(3)
        names = [te[i] for i in c]
        n_col = sum(colored.get(f, False) for f in names); n_hot = sum(1 for f in names if hot.get(f, 0) > 0)
        seg_out.append({"seg": k, "frames": names, "nn_votes": votes, "nn_sim_p50": float(np.median(sims)), "colored": n_col, "hot_frames": n_hot})
        if k < 30:
            print(f" {k:3d} {len(c):5d}  {str(votes):28s} {np.median(sims):.3f}/{sims.max():.3f}  {n_col:7d}  {n_hot:4d}/{len(c):<4d}  {min(names)}..{max(names)}")
    rest = comps[30:]
    if rest:
        names = [te[i] for c in rest for i in c]
        print(f" rest {len(rest)} segs, {len(names)} frames: colored {sum(colored.get(f, False) for f in names)}, hot_frames {sum(1 for f in names if hot.get(f, 0) > 0)}")
    if a.out:
        json.dump(seg_out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
        print("[out]", a.out)


if __name__ == "__main__":
    main()
