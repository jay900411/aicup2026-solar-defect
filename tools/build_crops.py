#!/usr/bin/env python3
"""建立模組切片資料。
GT 模式（訓練用，全部影格）：python -X utf8 tools/build_crops.py --train <.../train> --groups <csv> --mod IR --out <derived/crops>
預測模式（驗證／測試用）：python -X utf8 tools/build_crops.py --pred <pred.json> --image-root <含 train/ 或 test/ 的資料夾> --mod IR --out <dir> [--ironbow lut.json] [--eo-pred <EO 分類結果 json>]
"""
import argparse, csv, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.data.crops import build_crops


def rect_jitter(points, rng, rect=True, scale=0.04, shift=0.02, rot_deg=2.0):
    """把 GT 多邊形換成最小面積矩形（模擬偵測器輸出），再隨機縮放／平移／旋轉。"""
    import cv2, numpy as np
    p = np.asarray(points, np.float32)
    if rect:
        p = cv2.boxPoints(cv2.minAreaRect(p)).astype(np.float32)
    c = p.mean(0)
    s = 1.0 + rng.uniform(-scale, scale)
    th = np.deg2rad(rng.uniform(-rot_deg, rot_deg))
    Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], np.float32)
    ext = p.max(0) - p.min(0)
    d = np.array([rng.uniform(-shift, shift) * ext[0], rng.uniform(-shift, shift) * ext[1]], np.float32)
    q = (p - c) @ Rm.T * s + c + d
    return [(float(x), float(y)) for x, y in q]


def gt_items(train, groups_csv, mod, rect=False, jitter=0, seed=0):
    import random
    from spkit.data.labelme import load_train_gt, frame_ids, key_for
    from spkit.data.splits import load_groups
    from spkit.text.reason_rules import reason_category
    rng = random.Random(seed)
    groups = load_groups(groups_csv)
    frames = frame_ids(train, mod)
    gt = load_train_gt(train, frames=frames, modalities=("EO", "IR"))
    items = []
    for fr in frames:
        objs = gt[key_for("train", mod, fr)]
        eo_crack = sum(1 for o in gt[key_for("train", "EO", fr)] if o["label"] == "crack")
        quads, labels, cats = [], [], []
        for o in objs:
            variants = [rect_jitter(o["points"], rng, rect=rect, scale=0.0, shift=0.0, rot_deg=0.0)] if rect else [o["points"]]
            variants += [rect_jitter(o["points"], rng, rect=rect) for _ in range(jitter)]
            for q in variants:
                quads.append(q); labels.append(o["label"]); cats.append(reason_category(o["label"], o["reason"]) if o["label"] in ("hotspot", "crack") else None)
        items.append({"key": key_for("train", mod, fr), "image_path": os.path.join(train, mod, "image", fr + ".jpg"),
                      "quads": quads, "labels": labels, "cats": cats, "frame": fr, "group": groups.get(fr, ""), "eo_crack_count": eo_crack})
    return items


def pred_items(pred_json, image_root, mod, eo_pred_json=None, eo_gt_train=None):
    d = json.load(open(pred_json, encoding="utf-8"))
    eo_crack = {}
    if eo_gt_train:  # 僅供驗證：用 GT 的 EO 裂縫數（模擬完美的 EO 分類器）
        from spkit.data.labelme import frame_ids, load_label
        for fr in frame_ids(eo_gt_train, "EO"):
            j = load_label(os.path.join(eo_gt_train, "EO", "label", fr + ".json"))
            eo_crack[fr] = sum(1 for s in j.get("shapes", []) if s["label"] == "crack")
    if eo_pred_json:
        e = json.load(open(eo_pred_json, encoding="utf-8"))
        for k, objs in e.items():
            fr = os.path.splitext(os.path.basename(k))[0]
            eo_crack[fr] = sum(1 for o in objs if o.get("label") == "crack")
    items = []
    for key, objs in d["pred"].items():
        fr = os.path.splitext(os.path.basename(key))[0]
        img_path = os.path.join(image_root, *key.split("/"))  # image_root 是含 train/ 或 test/ 的那一層
        if not os.path.exists(img_path):
            raise SystemExit(f"找不到影像：{img_path}（key={key}，image_root 應是含 train/ 或 test/ 的資料夾）")
        items.append({"key": key, "image_path": img_path,
                      "quads": [o["points"] for o in objs], "labels": None, "cats": None,
                      "frame": fr, "group": "", "eo_crack_count": eo_crack.get(fr, 0)})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train"); ap.add_argument("--groups"); ap.add_argument("--pred"); ap.add_argument("--image-root"); ap.add_argument("--eo-pred"); ap.add_argument("--eo-gt", help="驗證用：從此 train 根目錄的 EO GT 取裂縫數")
    ap.add_argument("--mod", required=True, choices=("EO", "IR")); ap.add_argument("--out", required=True); ap.add_argument("--ironbow")
    ap.add_argument("--rect", action="store_true", help="GT 模式：改用最小面積矩形（模擬偵測框）"); ap.add_argument("--jitter", type=int, default=0, help="GT 模式：每個物件額外產生 N 個抖動變體")
    ap.add_argument("--simulate-ironbow", action="store_true", help="驗證用：IR 影像先上色再反轉（需 --ironbow）")
    ap.add_argument("--size", default="80x128", help="切片寬x高（預設 80x128；EO 高解析可用 160x256）")
    ap.add_argument("--simulate-mode", default="fixed", choices=("fixed", "stretch", "quantile", "he"), help="fixed：固定查表上色（B15 原版）；stretch：每張影像線性拉伸、頂端削平；quantile：p1/p50/頂端對齊測試偽彩色後上色；he：段 0 實測成像（每張等化→色盤→--sim-chroma-down→JPEG 4:4:4，--sim-quality）"); ap.add_argument("--clip-frac", type=float, default=0.009)
    ap.add_argument("--sim-quality", type=int, default=90, help="模擬上色的 JPEG 品質（測試集偽彩色是 95；預設 90 維持舊行為）")
    ap.add_argument("--sim-sampling", default=None, choices=("420", "444"), help="模擬上色的 JPEG 色度取樣（測試集是 444；不給＝OpenCV 預設 4:2:0）")
    ap.add_argument("--ironbow-mode", default="nearest", choices=("nearest", "luma"), help="偽彩色反查：nearest＝最近色（預設，舊行為）；luma＝只用亮度（色度在邊緣被平均時較準）")
    ap.add_argument("--sim-chroma-down", type=int, default=1, help="模擬上色後把色度降到 1/N 解析度再放大（亮度不動）；1＝不處理（預設，舊行為）")
    ap.add_argument("--frame-eq", default="none", choices=("none", "he"), help="IR 每張影格先做直方圖等化再切片（訓練與測試要一致）；none＝不做（預設，舊行為）")
    ap.add_argument("--sim-scale-long", type=float, default=0.0, help="段 0 尺度模擬（11/18）：成像前把整張 IR 影格縮小到模組長邊約這個像素數（段 0 約 61；只縮不放）；0＝不處理（預設，舊行為）")
    ap.add_argument("--keep-color", action="store_true", help="IR 切片保留原色（不反查；形狀同 EO），給原色分類器（train_cls --color）用；相對溫度特徵仍用反查灰階；需要 --ironbow")
    a = ap.parse_args()
    lut = None
    if a.ironbow:
        from spkit.data.ironbow import IronbowLUT
        lut = IronbowLUT.load(a.ironbow, fast=(a.ironbow_mode == "nearest"))
        lut.mode = a.ironbow_mode
    items = gt_items(a.train, a.groups, a.mod, a.rect, a.jitter) if a.train else pred_items(a.pred, a.image_root, a.mod, a.eo_pred, a.eo_gt)
    cw, ch = [int(v) for v in a.size.split("x")]
    m = build_crops(items, a.out, a.mod, lut, a.simulate_ironbow, cw, ch, a.simulate_mode, a.clip_frac,
                    sim_quality=a.sim_quality, sim_sampling=a.sim_sampling, sim_chroma_down=a.sim_chroma_down, frame_eq=a.frame_eq, keep_color=a.keep_color,
                    sim_scale_long=a.sim_scale_long)
    n = sum(1 for _ in open(m, encoding="utf-8")) - 1
    print(f"[crops] {a.mod} items={len(items)} crops={n} manifest={m}")


if __name__ == "__main__":
    main()
