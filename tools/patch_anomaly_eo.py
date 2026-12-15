#!/usr/bin/env python3
"""EO 裂縫的「影像內 patch 異常」：每片模組以原圖透視攤平（較高解析度），取 ImageNet 預訓練 CNN 的中層特徵為 patch 向量；
對每片模組，記憶庫＝同一張影像「其他模組」的 patch，模組內每個 patch 的異常＝到記憶庫的最近距離；模組分數＝top-k patch 平均。
完全不訓練 → 天生跨航次。回報各群組 AUC、裂縫影像的 top-1 命中率、以影像內 z 分數為門檻的 P/R/F1。
用法: python -X utf8 tools/patch_anomaly_eo.py --train <.../train> --groups <csv> [--size 192x320] [--layer 2] [--topk 5] [--max-images 400]"""
import argparse, collections, json, os, random, sys, time
import numpy as np, cv2, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.data.splits import load_groups
from spkit.data.crops import ordered_quad


def warp(img, pts, W, H):
    q = ordered_quad(pts)
    M = cv2.getPerspectiveTransform(q, np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32))
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--groups", required=True)
    ap.add_argument("--size", default="192x320"); ap.add_argument("--layer", type=int, default=2); ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--max-images", type=int, default=400); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--arch", default="wide_resnet50_2")
    a = ap.parse_args(); rng = random.Random(a.seed)
    W, H = [int(x) for x in a.size.split("x")]
    import timm
    model = timm.create_model(a.arch, pretrained=True, features_only=True, out_indices=(a.layer,)).cuda().eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda(); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    g = load_groups(a.groups)
    lab_dir = os.path.join(a.train, "EO", "label"); img_dir = os.path.join(a.train, "EO", "image")
    frames = sorted(g)
    crack_frames = [f for f in frames if any(s["label"] == "crack" for s in json.load(open(os.path.join(lab_dir, f + ".json"), encoding="utf-8"))["shapes"])]
    other = [f for f in frames if f not in set(crack_frames)]; rng.shuffle(other)
    use = crack_frames + other[:max(0, a.max_images - len(crack_frames))]
    print(f"[data] crack frames {len(crack_frames)}, total used {len(use)}", flush=True)
    scores, labels, groups, keys = [], [], [], []
    t = time.time()
    for n, f in enumerate(use):
        j = json.load(open(os.path.join(lab_dir, f + ".json"), encoding="utf-8")); img = cv2.imread(os.path.join(img_dir, f + ".jpg"))
        shapes = j["shapes"]
        if len(shapes) < 3:
            continue
        crops = np.stack([warp(img, s["points"], W, H)[:, :, ::-1] for s in shapes])  # RGB
        x = torch.from_numpy(np.ascontiguousarray(crops)).cuda().permute(0, 3, 1, 2).float() / 255.0
        with torch.no_grad():
            feat = model((x - mean) / std)[0]  # (M, C, h, w)
            feat = torch.nn.functional.avg_pool2d(feat, 3, 1, 1)  # 局部鄰域平均（PatchCore 作法）
            M, C, h, w = feat.shape
            P = feat.permute(0, 2, 3, 1).reshape(M, h * w, C)
            # 去掉邊框 patch（邊緣常有框線、背景）
            mask = torch.zeros(h, w, dtype=torch.bool, device=P.device); mask[1:-1, 1:-1] = True
            P = P[:, mask.reshape(-1)]
            allp = P.reshape(-1, C); owner = torch.arange(M, device=P.device).repeat_interleave(P.shape[1])
            for i in range(M):
                bank = allp[owner != i]
                d = torch.cdist(P[i], bank)  # (np, nbank)
                nn = d.min(1).values
                s = nn.topk(min(a.topk, nn.numel())).values.mean().item()
                scores.append(s); labels.append(shapes[i]["label"] == "crack"); groups.append(g[f]); keys.append(f)
        if n % 50 == 0:
            print(f"  {n}/{len(use)} images {time.time() - t:.0f}s", flush=True)
    S = np.array(scores); y = np.array(labels); G = np.array(groups); K = np.array(keys)
    Z = np.zeros_like(S)
    for k in set(K):
        idx = np.where(K == k)[0]; med = np.median(S[idx]); mad = np.median(np.abs(S[idx] - med)) * 1.4826 + 1e-6
        Z[idx] = (S[idx] - med) / mad
    from sklearn.metrics import roc_auc_score
    print(f"[patch anomaly {a.arch} layer{a.layer} {W}x{H} top{a.topk}] modules {len(S)} cracks {int(y.sum())}")
    for grp in sorted(set(G)):
        m = G == grp
        if y[m].sum() and (~y[m]).sum():
            print(f"  {grp}: cracks {int(y[m].sum())}/{int(m.sum())} AUC raw {roc_auc_score(y[m], S[m]):.3f} z {roc_auc_score(y[m], Z[m]):.3f}")
    hit = collections.Counter(); tot = collections.Counter()
    for k in set(K[y]):
        idx = np.where(K == k)[0]; tot[G[idx[0]]] += 1; hit[G[idx[0]]] += int(y[idx[np.argmax(Z[idx])]])
    print("  top-1 hit in crack images:", {grp: f"{hit[grp]}/{tot[grp]}" for grp in sorted(tot)})
    for zt in (3, 5, 8, 12, 20):
        pr = Z >= zt; tp = int((pr & y).sum()); fp = int((pr & ~y).sum()); fn = int((~pr & y).sum())
        P = tp / (tp + fp) if tp + fp else 0; R = tp / (tp + fn) if tp + fn else 0
        print(f"  z>={zt}: P {P:.3f} R {R:.3f} F1 {2*P*R/(P+R) if P+R else 0:.3f} (tp {tp} fp {fp})")


if __name__ == "__main__":
    main()
