#!/usr/bin/env python3
"""量 GT 四邊形每條邊沿法線（朝外為正）±R px 的平均灰階剖面，以及預測框的相同剖面，看 GT 邊相對暗線／亮緣在哪。
用法: python -X utf8 tools/edge_profile.py --train <.../train> --groups <csv> --mod IR --group G02 [--pred <pred.json>] [--n 40]"""
import argparse, json, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.data.labelme import load_train_gt, key_for
from spkit.data.splits import load_groups


def profile(gray, quad, R=4, step=0.5):
    H, W = gray.shape; q = np.asarray(quad, np.float32); c = q.mean(0)
    offs = np.arange(-R, R + 1e-6, step); acc = np.zeros(len(offs)); cnt = 0
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]; e = p1 - p0; L = np.linalg.norm(e)
        if L < 6: continue
        t = e / L; nrm = np.array([-t[1], t[0]], np.float32)
        if np.dot(nrm, c - p0) > 0: nrm = -nrm
        ts = np.linspace(0.15, 0.85, max(int(L / 2), 6)); base = p0[None] + ts[:, None] * e[None]
        for j, d in enumerate(offs):
            pts = base + d * nrm[None]; xs = np.clip(np.round(pts[:, 0]).astype(int), 0, W - 1); ys = np.clip(np.round(pts[:, 1]).astype(int), 0, H - 1)
            acc[j] += gray[ys, xs].astype(np.float32).mean()
        cnt += 1
    return offs, (acc / cnt if cnt else acc)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--train", required=True); ap.add_argument("--groups", required=True); ap.add_argument("--mod", default="IR")
    ap.add_argument("--group", default="G02"); ap.add_argument("--pred", default=None); ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    g = load_groups(a.groups); frames = sorted(f for f in g if g[f] == a.group)
    if a.pred:
        pred = json.load(open(a.pred, encoding="utf-8"))["pred"]; frames = [f for f in frames if key_for("train", a.mod, f) in pred]
    frames = frames[:a.n]
    gt = load_train_gt(a.train, frames=frames, modalities=(a.mod,))
    offs = None; prof_gt = None; prof_pr = None; n_gt = n_pr = 0
    for fr in frames:
        k = key_for("train", a.mod, fr); gray = cv2.imread(os.path.join(a.train, a.mod, "image", fr + ".jpg"), 0)
        for o in gt[k]:
            offs, p = profile(gray, cv2.boxPoints(cv2.minAreaRect(np.asarray(o["points"], np.float32))) if len(o["points"]) != 4 else o["points"]); prof_gt = p if prof_gt is None else prof_gt + p; n_gt += 1
        if a.pred:
            for o in pred.get(k, []):
                offs, p = profile(gray, o["points"]); prof_pr = p if prof_pr is None else prof_pr + p; n_pr += 1
    print(f"[{a.mod} {a.group}] frames={len(frames)} gt_quads={n_gt} pred_quads={n_pr}")
    print(" offset(px, +=outward): " + " ".join(f"{o:+.1f}" for o in offs))
    print(" GT   profile         : " + " ".join(f"{v:4.0f}" for v in prof_gt / n_gt))
    if n_pr: print(" PRED profile         : " + " ".join(f"{v:4.0f}" for v in prof_pr / n_pr))
    pg = prof_gt / n_gt; print(f" GT: darkest at {offs[int(np.argmin(pg))]:+.1f}px, max gradient at {offs[int(np.argmax(np.abs(np.diff(pg))))]:+.1f}px")
    if n_pr: pp = prof_pr / n_pr; print(f" PRED: darkest at {offs[int(np.argmin(pp))]:+.1f}px, max gradient at {offs[int(np.argmax(np.abs(np.diff(pp))))]:+.1f}px")


if __name__ == "__main__":
    main()
