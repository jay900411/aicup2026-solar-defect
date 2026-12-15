#!/usr/bin/env python3
"""把某個測試段的 IR 影像畫出來：模組框（綠）、預測熱點（紅，p≥0.5）、p 最高的 3 片（黃，標 p 值）；可同時放幾張訓練群組的 GT 熱點範例對照。
用法: python -X utf8 tools/vis_test_segment.py --root <vision 根> --segments <test_segments.json> --seg 3 --det <det_ir.json> --cls <cls_ir.json> --out <jpg> [--n 9] [--no-hot-only] [--train-group G02]"""
import argparse, json, os, random, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.data.ironbow import IronbowLUT, is_colored


def draw(img, quads, probs, thr=0.5, scale=2):
    vis = cv2.resize(img, (img.shape[1] * scale, img.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    order = np.argsort(-np.asarray(probs)) if len(probs) else []
    top = set(order[:3].tolist()) if len(order) else set()
    for i, q in enumerate(quads):
        q2 = (np.asarray(q, np.float32) * scale).astype(np.int32)
        p = probs[i] if i < len(probs) else 0.0
        col = (0, 0, 255) if p >= thr else ((0, 255, 255) if i in top else (0, 200, 0))
        cv2.polylines(vis, [q2], True, col, 2 if (p >= thr or i in top) else 1)
        if i in top:
            cv2.putText(vis, f"{p:.2f}", tuple(int(v) for v in q2.mean(0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--segments", required=True); ap.add_argument("--seg", type=int, required=True)
    ap.add_argument("--det", required=True); ap.add_argument("--cls", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=9); ap.add_argument("--no-hot-only", action="store_true"); ap.add_argument("--train-group", default=None); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    R = a.root; rng = random.Random(a.seed)
    lut = IronbowLUT.load(os.path.join(R, "data", "derived", "ironbow_lut.json"))
    segs = json.load(open(a.segments, encoding="utf-8")); seg = segs[a.seg]
    det = json.load(open(a.det, encoding="utf-8"))["pred"]; cls = json.load(open(a.cls, encoding="utf-8"))
    frames = list(seg["frames"])
    def key(f): return f"test/IR/image/{f}.jpg"
    def nhot(f): return sum(1 for o in cls.get(key(f), []) if o["p_cls"][1] >= 0.5)
    if a.no_hot_only:
        frames = [f for f in frames if nhot(f) == 0]
    rng.shuffle(frames); frames = frames[:a.n]
    tiles = []
    ir_dir = os.path.join(R, "data", "test", "9_30_test_set", "test", "IR", "image")
    for f in frames:
        img = cv2.imread(os.path.join(ir_dir, f + ".jpg"), cv2.IMREAD_COLOR)
        if is_colored(img):
            img = cv2.cvtColor(lut.to_gray(img), cv2.COLOR_GRAY2BGR)
        objs = det.get(key(f), []); probs = {int(o["obj"]): o["p_cls"][1] for o in cls.get(key(f), [])}
        vis = draw(img, [o["points"] for o in objs], [probs.get(i, 0.0) for i in range(len(objs))])
        cv2.putText(vis, f"{f} seg{a.seg} hot={nhot(f)}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        tiles.append(cv2.resize(vis, (640, 512)))
    if a.train_group:
        from spkit.data.splits import load_groups
        g = load_groups(os.path.join(R, "data", "supplement", "SolarDefectDataset_supplement", "train_groups.csv"))
        tr = [f for f in sorted(g) if g[f] == a.train_group]; rng.shuffle(tr)
        T = os.path.join(R, "data", "train", "9_16_train_set", "train", "IR")
        for f in tr[:3]:
            img = cv2.imread(os.path.join(T, "image", f + ".jpg"), cv2.IMREAD_COLOR)
            j = json.load(open(os.path.join(T, "label", f + ".json"), encoding="utf-8"))
            quads = [s["points"] for s in j["shapes"]]; probs = [1.0 if s["label"] == "hotspot" else 0.0 for s in j["shapes"]]
            vis = draw(img, quads, probs)
            cv2.putText(vis, f"TRAIN {a.train_group} {f} (GT)", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
            tiles.append(cv2.resize(vis, (640, 512)))
    while len(tiles) % 3:
        tiles.append(np.zeros((512, 640, 3), np.uint8))
    sheet = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    cv2.imwrite(a.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 80]); print("[sheet]", a.out, sheet.shape)


if __name__ == "__main__":
    main()
