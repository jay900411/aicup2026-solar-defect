"""模組切片：把每個四邊形用透視轉換攤平成固定大小（直式），另取一個 2.5 倍範圍的環境切片；IR 另算相對溫度特徵。
輸出 memmap .npy（N, 2, H, W[, 3]）與 manifest.csv。"""
from __future__ import annotations
import csv
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

CROP_W, CROP_H = 80, 128
CTX_SCALE = 2.5
BLACK_T = 8


def ordered_quad(points: Sequence[Sequence[float]]) -> np.ndarray:
    p = np.asarray(points, np.float32)
    if len(p) != 4:
        p = cv2.boxPoints(cv2.minAreaRect(p))
    c = p.mean(0)
    ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
    p = p[np.argsort(ang)]
    e0 = np.linalg.norm(p[1] - p[0])
    e1 = np.linalg.norm(p[2] - p[1])
    if e0 > e1:
        p = np.roll(p, -1, axis=0)
    return p.astype(np.float32)


def warp_module(img: np.ndarray, quad: np.ndarray, w: int = CROP_W, h: int = CROP_H) -> np.ndarray:
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def context_crop(img: np.ndarray, quad: np.ndarray, w: int = CROP_W, h: int = CROP_H, scale: float = CTX_SCALE) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    H, W = img.shape[:2]
    x0, y0 = quad.min(0)
    x1, y1 = quad.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bw, bh = max(x1 - x0, 4) * scale, max(y1 - y0, 4) * scale
    X0, Y0 = int(max(cx - bw / 2, 0)), int(max(cy - bh / 2, 0))
    X1, Y1 = int(min(cx + bw / 2, W)), int(min(cy + bh / 2, H))
    sub = img[Y0:Y1, X0:X1]
    if sub.size == 0:
        sub = np.zeros((4, 4) + img.shape[2:], img.dtype)
    return cv2.resize(sub, (w, h), interpolation=cv2.INTER_AREA), (X0, Y0, X1, Y1)


def relative_temperature(gray: np.ndarray, quad: np.ndarray) -> Tuple[float, float, float]:
    """(模組平均 − 環境非黑中位數, 模組 95 百分位 − 環境中位數, 模組內最大值 − 模組中位數)，以 0..255 灰階計。"""
    H, W = gray.shape[:2]
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(quad).astype(np.int32)], 1)
    inside = gray[m.astype(bool)]
    if inside.size == 0:
        return 0.0, 0.0, 0.0
    _, (X0, Y0, X1, Y1) = context_crop(gray, quad)
    ctx = gray[Y0:Y1, X0:X1]
    cm = m[Y0:Y1, X0:X1]
    outside = ctx[(cm == 0) & (ctx > BLACK_T)]
    ref = float(np.median(outside)) if outside.size > 20 else float(np.median(inside))
    return float(inside.mean() - ref), float(np.percentile(inside, 95) - ref), float(inside.max() - np.median(inside))


def frame_scale(quads, target_long: float) -> float:
    """段 0 尺度模擬（11/18）：整張影格的縮小倍數＝目標模組長邊÷本影格模組長邊中位數，只縮不放（≤1）。
    長邊取 ordered_quad 的 p1→p2 與 p3→p0 兩邊平均（p0→p1 是短邊）。target_long≤0 或沒有模組時回傳 1。"""
    if not target_long or target_long <= 0 or not len(quads):
        return 1.0
    longs = []
    for q in quads:
        p = ordered_quad(q)
        longs.append((np.linalg.norm(p[2] - p[1]) + np.linalg.norm(p[0] - p[3])) / 2.0)
    med = float(np.median(longs))
    return 1.0 if med <= 0 else float(min(1.0, target_long / med))


def build_crops(items: List[dict], out_dir: str, modality: str, lut=None, simulate: bool = False,
                crop_w: int = CROP_W, crop_h: int = CROP_H, simulate_mode: str = "fixed", clip_frac: float = 0.009,
                sim_quality: int = 90, sim_sampling=None, sim_chroma_down: int = 1, frame_eq: str = "none",
                keep_color: bool = False, sim_scale_long: float = 0.0) -> str:
    """items: [{key, image_path, quads: [(4,2)], labels: [str] | None, cats: [str|None] | None, frame, group, eo_crack_count}]
    寫出 out_dir/crops_{modality}.npy 與 manifest_{modality}.csv；回傳 manifest 路徑。
    sim_quality／sim_sampling：模擬上色的 JPEG 品質與色度取樣（測試集偽彩色是 q95、'444'；預設 90／None 維持舊行為）。
    keep_color（只限 IR，11/17 原色分類器）：切片保留 BGR 原色（形狀同 EO），偽彩色不反查；相對溫度特徵仍用查表反查的灰階算。
    需要 lut；不能和 frame_eq 併用。
    sim_scale_long（只限 IR，11/18 段 0 尺度模擬）：>0 時，成像前先把整張影格用 INTER_AREA 縮小到模組長邊約等於這個像素數
    （只縮不放，見 frame_scale）；上色、反查、切片與相對溫度特徵都在縮小後的影格上做；清單的 quad 仍記原始座標。0＝不處理（預設，舊行為）。"""
    color_ir = bool(keep_color) and modality == "IR"
    if color_ir and lut is None:
        raise ValueError("keep_color needs the ironbow LUT (relative-temperature features use the inverted gray)")
    if color_ir and frame_eq != "none":
        raise ValueError("keep_color cannot be combined with frame_eq")
    os.makedirs(out_dir, exist_ok=True)
    n = sum(len(it["quads"]) for it in items)
    shape = (n, 2, crop_h, crop_w) if (modality == "IR" and not color_ir) else (n, 2, crop_h, crop_w, 3)
    arr = np.lib.format.open_memmap(os.path.join(out_dir, f"crops_{modality}.npy"), mode="w+", dtype=np.uint8, shape=shape)
    rows = []
    i = 0
    for it in items:
        img = cv2.imread(it["image_path"], cv2.IMREAD_COLOR)
        sx = sy = 1.0
        if sim_scale_long and modality == "IR":
            s = frame_scale(it["quads"], sim_scale_long)
            if s < 1.0:
                H0, W0 = img.shape[:2]
                nw, nh = max(1, int(round(W0 * s))), max(1, int(round(H0 * s)))
                img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
                sx, sy = nw / W0, nh / H0
        if simulate and lut is not None and modality == "IR":
            g0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if simulate_mode == "he":  # 段 0 實測成像（11/17）：整張每張等化→色盤→色度降解析度→JPEG 4:4:4，下面再用同一查表反查
                from spkit.data.ironbow import render_he_pseudocolor
                img = render_he_pseudocolor(g0, lut.palette, jpeg_quality=sim_quality, chroma_down=sim_chroma_down)
            else:
                if simulate_mode in ("stretch", "quantile"):  # 每張影像拉伸範圍、頂端削平（見 ironbow.stretch_for_palette）
                    from spkit.data.ironbow import stretch_for_palette
                    g0 = stretch_for_palette(g0, clip_frac, mode="quantile" if simulate_mode == "quantile" else "linear")
                img = lut.colorize(g0, sim_quality, sampling=sim_sampling, chroma_down=sim_chroma_down)
        feat_gray = None  # keep_color 時偽彩色影格的反查灰階（只給相對溫度特徵用）
        if lut is not None and modality == "IR":
            from spkit.data.ironbow import is_colored
            if is_colored(img):
                if color_ir:
                    feat_gray = lut.to_gray(img)
                else:
                    img = cv2.cvtColor(lut.to_gray(img), cv2.COLOR_GRAY2BGR)
        gray = feat_gray if feat_gray is not None else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if frame_eq == "he" and modality == "IR":  # 每張影格直方圖等化（11/17：段 0 偽彩色是等化型自動增益），切片與相對溫度特徵都用等化後的影格
            from spkit.data.ironbow import equalize_frame
            gray = equalize_frame(gray)
        elif frame_eq != "none":
            raise ValueError(f"unknown frame_eq {frame_eq!r}")
        src = gray if (modality == "IR" and not color_ir) else img
        for j, q in enumerate(it["quads"]):
            quad0 = ordered_quad(q)
            quad = quad0 if (sx == 1.0 and sy == 1.0) else (quad0 * np.array([sx, sy], np.float32)).astype(np.float32)
            mod = warp_module(src, quad, crop_w, crop_h)
            ctx, _ = context_crop(src, quad, crop_w, crop_h)
            arr[i, 0] = mod
            arr[i, 1] = ctx
            rt, rp, rm = relative_temperature(gray, quad) if modality == "IR" else (0.0, 0.0, 0.0)
            lab = it["labels"][j] if it.get("labels") else ""
            cat = (it["cats"][j] or "") if it.get("cats") else ""
            rows.append({"idx": i, "key": it["key"], "frame": it.get("frame", ""), "group": it.get("group", ""), "obj": j,
                         "label": lab, "cat": cat, "eo_crack_count": it.get("eo_crack_count", 0),
                         "rel_mean": f"{rt:.2f}", "rel_p95": f"{rp:.2f}", "intra_max": f"{rm:.2f}",
                         "quad": ";".join(f"{x:.1f},{y:.1f}" for x, y in quad0)})
            i += 1
    arr.flush()
    mpath = os.path.join(out_dir, f"manifest_{modality}.csv")
    with open(mpath, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["idx"])
        w.writeheader()
        w.writerows(rows)
    return mpath
