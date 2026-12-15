#!/usr/bin/env python3
"""原解析度檢視真實裂縫：從訓練集各群組取幾片裂縫模組（以 GT 多邊形透視攤平到原始解析度），並排成拼貼，旁邊放同影像的一片正常模組對照。
用法: python -X utf8 tools/vis_real_cracks.py --train <.../train> --groups <csv> --out <jpg> [--per-group 4]"""
import argparse, json, os, random, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.data.splits import load_groups
from spkit.data.crops import ordered_quad


def warp_native(img, pts, H=300):
    q = ordered_quad(pts)
    w = int(np.linalg.norm(q[1] - q[0])); h = int(np.linalg.norm(q[3] - q[0]))
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    M = cv2.getPerspectiveTransform(q, dst)
    out = cv2.warpPerspective(img, M, (w, h))
    s = H / max(h, 1)
    return cv2.resize(out, (max(int(w * s), 1), H)), (w, h)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--train", required=True); ap.add_argument("--groups", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--per-group", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); rng = random.Random(a.seed)
    g = load_groups(a.groups)
    rows = []
    for grp in ("G04", "G01", "G07"):
        frames = [f for f in sorted(g) if g[f] == grp]; rng.shuffle(frames)
        picked = 0
        for f in frames:
            j = json.load(open(os.path.join(a.train, "EO", "label", f + ".json"), encoding="utf-8"))
            cracks = [s for s in j["shapes"] if s["label"] == "crack"]; normals = [s for s in j["shapes"] if s["label"] != "crack"]
            if not cracks:
                continue
            img = cv2.imread(os.path.join(a.train, "EO", "image", f + ".jpg"), cv2.IMREAD_COLOR)
            c, (cw, ch) = warp_native(img, cracks[0]["points"])
            n, _ = warp_native(img, normals[0]["points"]) if normals else (np.zeros_like(c), None)
            label = f"{grp} {f} crack {cw}x{ch}px"
            cv2.putText(c, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.putText(n, "normal", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            rows.append(np.hstack([c, np.zeros((300, 6, 3), np.uint8), n]))
            picked += 1
            if picked >= a.per_group:
                break
    width = max(r.shape[1] for r in rows)
    rows = [np.hstack([r, np.zeros((r.shape[0], width - r.shape[1], 3), np.uint8)]) for r in rows]
    half = (len(rows) + 1) // 2
    left = np.vstack(rows[:half]); right = np.vstack(rows[half:] + [np.zeros((300, width, 3), np.uint8)] * (half - len(rows[half:])))
    sheet = np.hstack([left, np.zeros((left.shape[0], 10, 3), np.uint8), right])
    cv2.imwrite(a.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85]); print("[sheet]", a.out, sheet.shape)


if __name__ == "__main__":
    main()
