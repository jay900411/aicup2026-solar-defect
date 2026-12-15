#!/usr/bin/env python3
"""測試集與訓練集的相似度分析：每張影像取 CNN 全域特徵（timm convnext_tiny，ImageNet 預訓練），
算 (1) 訓練影格的最近鄰（排除自己）相似度、同群組比例；(2) 訓練影格到「其他群組」的最近鄰相似度；
(3) 測試影格到訓練集的最近鄰相似度與所屬群組分布。用來判斷測試集是同航次（隨機切）還是新航次／新場域。
用法: python -X utf8 tools/test_train_similarity.py --root <vision 根> --mod EO [--out <json>]"""
import argparse, collections, json, os, sys
import numpy as np, cv2, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.data.splits import load_groups


def embed(paths, model, gray_to_rgb, lut=None):
    from spkit.data.ironbow import is_colored
    feats = []
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    batch = []
    def flush():
        x = torch.from_numpy(np.stack(batch)).cuda().permute(0, 3, 1, 2).float() / 255.0
        with torch.no_grad():
            f = model((x - mean) / std)
        feats.append(torch.nn.functional.normalize(f.float(), dim=1).cpu().numpy()); batch.clear()
    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if lut is not None and is_colored(img):
            img = cv2.cvtColor(lut.to_gray(img), cv2.COLOR_GRAY2BGR)
        if gray_to_rgb:
            img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        img = cv2.resize(img, (384, 224), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        batch.append(np.ascontiguousarray(img))
        if len(batch) == 64:
            flush()
    if batch:
        flush()
    return np.concatenate(feats)


def q(v):
    v = np.sort(np.asarray(v)); n = len(v)
    return f"n={n} p10={v[int(.1*n)]:.3f} p25={v[int(.25*n)]:.3f} p50={v[n//2]:.3f} p75={v[int(.75*n)]:.3f} p90={v[int(.9*n)]:.3f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--mod", default="EO"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import timm
    R = a.root
    tr_dir = os.path.join(R, "data", "train", "9_16_train_set", "train", a.mod, "image")
    te_dir = os.path.join(R, "data", "test", "9_30_test_set", "test", a.mod, "image")
    groups = load_groups(os.path.join(R, "data", "supplement", "SolarDefectDataset_supplement", "train_groups.csv"))
    tr = sorted(os.path.splitext(f)[0] for f in os.listdir(tr_dir) if f.endswith(".jpg"))
    te = sorted(os.path.splitext(f)[0] for f in os.listdir(te_dir) if f.endswith(".jpg"))
    lut = None
    if a.mod == "IR":
        from spkit.data.ironbow import IronbowLUT
        lut = IronbowLUT.load(os.path.join(R, "data", "derived", "ironbow_lut.json"))
    model = timm.create_model("convnext_tiny", pretrained=True, num_classes=0).cuda().eval()
    Ftr = embed([os.path.join(tr_dir, f + ".jpg") for f in tr], model, a.mod == "IR", lut)
    Fte = embed([os.path.join(te_dir, f + ".jpg") for f in te], model, a.mod == "IR", lut)
    g = np.array([groups[f] for f in tr])
    S = Ftr @ Ftr.T; np.fill_diagonal(S, -1)
    nn = S.argmax(1); nn_sim = S.max(1)
    same = (g[nn] == g)
    other = S.copy(); other[g[:, None] == g[None, :]] = -1
    nn_other_sim = other.max(1)
    St = Fte @ Ftr.T; te_nn = St.argmax(1); te_sim = St.max(1); te_grp = g[te_nn]
    print(f"[{a.mod}] train={len(tr)} test={len(te)}")
    print(" train→train NN (排除自己):", q(nn_sim), f"| NN 同群組比例 {same.mean():.3f}")
    print(" train→其他群組 NN        :", q(nn_other_sim))
    print(" test →train NN           :", q(te_sim))
    thr_same = np.percentile(nn_other_sim, 95)
    print(f" 以『跨群組 NN 的 95 百分位』{thr_same:.3f} 為界：test 高於此界的比例 {np.mean(te_sim > thr_same):.3f}；train 高於此界的比例 {np.mean(nn_sim > thr_same):.3f}")
    print(" test 最近鄰所屬群組:", dict(sorted(collections.Counter(te_grp).items())))
    print(" train 群組大小     :", dict(sorted(collections.Counter(g).items())))
    # 測試影格之間的最近鄰（看測試集內部是否也是連續航拍）
    Ste = Fte @ Fte.T; np.fill_diagonal(Ste, -1)
    print(" test →test NN            :", q(Ste.max(1)))
    if a.out:
        json.dump({"test": te, "test_nn_train": [tr[i] for i in te_nn], "test_nn_sim": te_sim.tolist(), "test_nn_group": te_grp.tolist()}, open(a.out, "w", encoding="utf-8"))
        print("[out]", a.out)


if __name__ == "__main__":
    main()
