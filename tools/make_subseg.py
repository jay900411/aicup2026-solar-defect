#!/usr/bin/env python3
"""群組內分段保留協定（subseg）：以 EO 影像 CNN 特徵把每個群組的影格切成拍攝段（相似度 > thr 的連通元件），
列出每段的影格數與含裂縫／熱點的影格數，再把段分配到 K 折（每折在每個群組都拿走一部分段，讓同一片缺陷的「其他角度」留在訓練）。
輸出 JSON：{frame: fold}。用法: python -X utf8 tools/make_subseg.py --root <vision 根> --out <derived/subseg_folds.json> [--thr 0.96] [--k 3]"""
import argparse, collections, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_train_similarity import embed
from test_flights import components
from spkit.data.splits import load_groups


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.96); ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--mode", default="subview", choices=("subseg", "subview"), help="subseg：整段分折；subview：段內 k-means 視角分群後分折")
    a = ap.parse_args()
    import timm
    R = a.root; T = os.path.join(R, "data", "train", "9_16_train_set", "train")
    groups = load_groups(os.path.join(R, "data", "supplement", "SolarDefectDataset_supplement", "train_groups.csv"))
    frames = sorted(groups)
    model = timm.create_model("convnext_tiny", pretrained=True, num_classes=0).cuda().eval()
    F = embed([os.path.join(T, "EO", "image", f + ".jpg") for f in frames], model, False)
    anom = {}
    for f in frames:
        eo = json.load(open(os.path.join(T, "EO", "label", f + ".json"), encoding="utf-8")); ir = json.load(open(os.path.join(T, "IR", "label", f + ".json"), encoding="utf-8"))
        anom[f] = (any(s["label"] == "crack" for s in eo["shapes"]), any(s["label"] == "hotspot" for s in ir["shapes"]))
    folds = {}
    for g in sorted(set(groups.values())):
        idx = [i for i, f in enumerate(frames) if groups[f] == g]
        S = F[idx] @ F[idx].T
        comps = components(S, a.thr)
        segs = [[frames[idx[j]] for j in c] for c in comps]
        info = [(len(s), sum(anom[f][0] for f in s), sum(anom[f][1] for f in s)) for s in segs]
        print(f"{g}: {len(segs)} segments; (frames, crack frames, hot frames): {info}")
        if a.mode == "subview":
            from sklearn.cluster import KMeans
            load = [0] * a.k; rot = 0
            for i, sg in enumerate(segs):
                if len(sg) >= 3 * a.k:
                    sid = [frames.index(f) for f in sg]
                    lab = KMeans(n_clusters=a.k, n_init=10, random_state=0).fit_predict(F[sid])
                    # 依群大小分到各折（讓每折都拿到這段的一個視角群）
                    order = sorted(range(a.k), key=lambda c: -int((lab == c).sum()))
                    for rank, c in enumerate(order):
                        fk = (rank + rot) % a.k
                        for f, l in zip(sg, lab):
                            if l == c:
                                folds[f] = fk
                    rot += 1
                else:
                    fk = min(range(a.k), key=lambda x: (load[x], x)); load[fk] += len(sg)
                    for f in sg:
                        folds[f] = fk
        else:
            # 依異常影格數由多到少，輪流分配到 K 折（讓每折都分到含異常的段）
            order = sorted(range(len(segs)), key=lambda i: (-(info[i][1] + info[i][2]), -info[i][0]))
            load = [0] * a.k
            for rank, i in enumerate(order):
                fk = min(range(a.k), key=lambda x: (load[x], x)) if info[i][1] + info[i][2] == 0 else rank % a.k
                load[fk] += info[i][0]
                for f in segs[i]:
                    folds[f] = fk
    json.dump(folds, open(a.out, "w", encoding="utf-8"))
    for k in range(a.k):
        fs = [f for f in frames if folds[f] == k]
        print(f"fold {k}: frames {len(fs)} crack frames {sum(anom[f][0] for f in fs)} hot frames {sum(anom[f][1] for f in fs)} | by group:",
              dict(collections.Counter(groups[f] for f in fs if anom[f][0] or anom[f][1])))
    print("[out]", a.out)


if __name__ == "__main__":
    main()
