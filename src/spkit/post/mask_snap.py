"""用塗黑遮罩修正偵測四邊形（B12）：
1. 非黑遮罩 → 連通區塊；落在黑區的框丟掉。
2. 每個區塊把像素分給「最近的偵測框」（距離轉換），每個框的區域 = 區塊 ∩ 其勢力範圍 → 取最小面積矩形。
   效果：自動裁掉黑區、無鄰居的邊外擴貼齊區塊邊界、有鄰居的邊在中線切開。
3. 區域比原框大太多（可能吞了漏檢的鄰居）就退回「原框 ∩ 區塊」的最小面積矩形；沒有任何框的區塊補成一個框。
"""
from __future__ import annotations
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

BLACK_T = 8


def nonblack_mask(img_bgr: np.ndarray, thresh: int = BLACK_T) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    m = (gray > thresh).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def quad_mask(quad: np.ndarray, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(quad).astype(np.int32)], 1)
    return m


def contour_quad_of_mask(region: np.ndarray) -> Optional[np.ndarray]:
    """用區塊的外輪廓近似成 4 點多邊形（可表示透視梯形）；近似不到 4 點就回 None。"""
    cnts, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    peri = cv2.arcLength(c, True)
    for eps in (0.01, 0.02, 0.03, 0.05, 0.08):
        ap = cv2.approxPolyDP(c, eps * peri, True)
        if len(ap) == 4:
            q = ap.reshape(4, 2).astype(np.float32)
            if cv2.contourArea(q) >= 0.9 * cv2.contourArea(c):
                # 像素中心 → 邊界：外擴 0.5 px
                cc = q.mean(0)
                d = q - cc
                n = np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
                return (q + d / n * 0.5 * np.sqrt(2)).astype(np.float32)
            return None
    return None


def min_area_quad_of_mask(region: np.ndarray) -> Optional[np.ndarray]:
    ys, xs = np.nonzero(region)
    if len(xs) < 4:
        return None
    pts = np.stack([xs, ys], 1).astype(np.float32)
    rect = cv2.minAreaRect(pts)
    q = cv2.boxPoints(rect)
    # 像素中心 → 邊界：外擴 0.5 px
    c = q.mean(0)
    d = q - c
    n = np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
    return (q + d / n * 0.5 * np.sqrt(2)).astype(np.float32)


def _local_quad_mask(quad: np.ndarray, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(quad, np.float32) - (x0, y0)).astype(np.int32)], 1)
    return m


def _quad_bbox(quad: np.ndarray, H: int, W: int, pad: int = 2):
    q = np.asarray(quad, np.float32)
    x0 = int(max(np.floor(q[:, 0].min()) - pad, 0)); y0 = int(max(np.floor(q[:, 1].min()) - pad, 0))
    x1 = int(min(np.ceil(q[:, 0].max()) + pad + 1, W)); y1 = int(min(np.ceil(q[:, 1].max()) + pad + 1, H))
    return x0, y0, max(x1 - x0, 0), max(y1 - y0, 0)


def snap_quads(img_bgr: np.ndarray, quads: Sequence[np.ndarray], min_keep_frac: float = 0.3,
               max_grow: float = 1.35, min_component_area: int = 40, add_uncovered: bool = True,
               rect_fill_min: float = 0.80, use_contour: bool = True) -> Tuple[List[np.ndarray], List[int]]:
    """與 snap_quads_reference 相同的演算法，但所有遮罩都只在局部外接框內計算（大影像快數十倍）。"""
    h, w = img_bgr.shape[:2]
    mask = nonblack_mask(img_bgr)
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    quads = [np.asarray(q, np.float32) for q in quads]
    qinfo = []  # (x0, y0, bw, bh, local_mask, area)
    assign: List[int] = []
    for q in quads:
        x0, y0, bw, bh = _quad_bbox(q, h, w)
        if bw == 0 or bh == 0:
            qinfo.append(None); assign.append(-1); continue
        qm = _local_quad_mask(q, x0, y0, bw, bh)
        area = int(qm.sum())
        qinfo.append((x0, y0, bw, bh, qm, area))
        if area == 0:
            assign.append(-1); continue
        inside = qm.astype(bool) & (mask[y0:y0 + bh, x0:x0 + bw] > 0)
        if inside.sum() / area < min_keep_frac:
            assign.append(-1); continue
        labels = cc[y0:y0 + bh, x0:x0 + bw][inside]
        assign.append(int(np.bincount(labels, minlength=n_cc)[1:].argmax()) + 1)
    members_of = {}
    for i, a in enumerate(assign):
        if a > 0:
            members_of.setdefault(a, []).append(i)
    out: List[np.ndarray] = []
    src: List[int] = []
    for comp in range(1, n_cc):
        x, y, bw, bh, area = stats[comp]
        if area < min_component_area:
            continue
        members = members_of.get(comp, [])
        comp_local = (cc[y:y + bh, x:x + bw] == comp).astype(np.uint8)
        off = np.array((x, y), np.float32)
        if not members:
            if add_uncovered:
                fill = area / float(bw * bh) if bw * bh else 0.0
                q = contour_quad_of_mask(comp_local) if use_contour else None
                if q is None:
                    q = min_area_quad_of_mask(comp_local)
                if q is not None and fill >= 0.5:
                    out.append(q + off); src.append(-1)
            continue
        if len(members) == 1:
            i = members[0]
            q = contour_quad_of_mask(comp_local) if use_contour else None
            if q is None:
                q = min_area_quad_of_mask(comp_local)
            qa = qinfo[i][5] if qinfo[i] is not None else 0
            if q is not None and area <= max_grow * max(qa, 1) and area / max(cv2.contourArea(q), 1) >= rect_fill_min:
                out.append(q + off); src.append(i)
            else:
                region = _local_quad_mask(quads[i], x, y, bw, bh) * comp_local
                q2 = min_area_quad_of_mask(region)
                out.append((q2 + off) if q2 is not None else quads[i]); src.append(i)
            continue
        # 多個框：在區塊外接框（含 2 px 邊）內做距離轉換，像素分給最近的框
        x1, y1 = max(x - 2, 0), max(y - 2, 0)
        x2, y2 = min(x + bw + 2, w), min(y + bh + 2, h)
        sub = (cc[y1:y2, x1:x2] == comp).astype(np.uint8)
        dist = np.full((len(members), y2 - y1, x2 - x1), np.inf, np.float32)
        for k, i in enumerate(members):
            qm = _local_quad_mask(quads[i], x1, y1, x2 - x1, y2 - y1)
            dist[k] = cv2.distanceTransform(1 - qm, cv2.DIST_L2, 3)
        owner = dist.argmin(0)
        for k, i in enumerate(members):
            region = ((owner == k) & (sub > 0)).astype(np.uint8)
            qa = qinfo[i][5] if qinfo[i] is not None else 0
            q = min_area_quad_of_mask(region)
            if q is not None and region.sum() <= max_grow * max(qa, 1):
                out.append(q + (x1, y1)); src.append(i)
            else:
                clipped = _local_quad_mask(quads[i], x1, y1, x2 - x1, y2 - y1) * sub
                q2 = min_area_quad_of_mask(clipped)
                out.append((q2 + (x1, y1)) if q2 is not None else quads[i]); src.append(i)
    final = []
    for q in out:
        q = np.asarray(q, np.float32).copy()
        q[:, 0] = np.clip(q[:, 0], 0, w)
        q[:, 1] = np.clip(q[:, 1], 0, h)
        final.append(q)
    return final, src


def snap_quads_reference(img_bgr: np.ndarray, quads: Sequence[np.ndarray], min_keep_frac: float = 0.3,
               max_grow: float = 1.35, min_component_area: int = 40, add_uncovered: bool = True,
               rect_fill_min: float = 0.80, use_contour: bool = True) -> Tuple[List[np.ndarray], List[int]]:
    """quads: list of (4,2) float 陣列（像素座標）。回傳 (修正後的四邊形清單, 來源索引：原框索引或 -1 表示補上的區塊)。"""
    h, w = img_bgr.shape[:2]
    mask = nonblack_mask(img_bgr)
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    quads = [np.asarray(q, np.float32) for q in quads]
    # 每個框落在非黑區的比例；指派到交集最大的區塊
    assign: List[int] = []
    for q in quads:
        qm = quad_mask(q, h, w)
        area = qm.sum()
        if area == 0:
            assign.append(-1)
            continue
        inside = qm * mask
        if inside.sum() / area < min_keep_frac:
            assign.append(-1)
            continue
        labels = cc[inside.astype(bool)]
        assign.append(int(np.bincount(labels, minlength=n_cc)[1:].argmax()) + 1)
    out: List[np.ndarray] = []
    src: List[int] = []
    for comp in range(1, n_cc):
        x, y, bw, bh, area = stats[comp]
        if area < min_component_area:
            continue
        members = [i for i, a in enumerate(assign) if a == comp]
        comp_mask = (cc == comp).astype(np.uint8)
        if not members:
            if add_uncovered:
                fill = area / float(bw * bh) if bw * bh else 0.0
                q = (contour_quad_of_mask(comp_mask) if use_contour else None)
                if q is None:
                    q = min_area_quad_of_mask(comp_mask)
                if q is not None and fill >= 0.5:
                    out.append(q)
                    src.append(-1)
            continue
        if len(members) == 1:
            i = members[0]
            q = contour_quad_of_mask(comp_mask) if use_contour else None
            if q is None:
                q = min_area_quad_of_mask(comp_mask)
            qa = quad_mask(quads[i], h, w).sum()
            if q is not None and area <= max_grow * max(qa, 1) and area / max(cv2.contourArea(q), 1) >= rect_fill_min:
                out.append(q)
                src.append(i)
            else:
                region = quad_mask(quads[i], h, w) * comp_mask
                q2 = min_area_quad_of_mask(region)
                out.append(q2 if q2 is not None else quads[i])
                src.append(i)
            continue
        # 多個框：在區塊的外接框內做距離轉換，像素分給最近的框
        x1, y1 = max(x - 2, 0), max(y - 2, 0)
        x2, y2 = min(x + bw + 2, w), min(y + bh + 2, h)
        sub = comp_mask[y1:y2, x1:x2]
        dist = np.full((len(members), y2 - y1, x2 - x1), np.inf, np.float32)
        for k, i in enumerate(members):
            qm = quad_mask(quads[i] - (x1, y1), y2 - y1, x2 - x1)
            dist[k] = cv2.distanceTransform(1 - qm, cv2.DIST_L2, 3)
        owner = dist.argmin(0)
        for k, i in enumerate(members):
            region = ((owner == k) & (sub > 0)).astype(np.uint8)
            qa = quad_mask(quads[i], h, w).sum()
            q = min_area_quad_of_mask(region)
            if q is not None and region.sum() <= max_grow * max(qa, 1):
                out.append(q + (x1, y1))
                src.append(i)
            else:
                clipped = quad_mask(quads[i] - (x1, y1), y2 - y1, x2 - x1) * sub
                q2 = min_area_quad_of_mask(clipped)
                out.append((q2 + (x1, y1)) if q2 is not None else quads[i])
                src.append(i)
    # 裁到影像範圍
    final = []
    for q in out:
        q = q.copy()
        q[:, 0] = np.clip(q[:, 0], 0, w)
        q[:, 1] = np.clip(q[:, 1], 0, h)
        final.append(q)
    return final, src


def refine_edges(gray: np.ndarray, quad: np.ndarray, radius: float = 2.5, step: float = 0.5, min_len: float = 6.0, mode: str = "gradient") -> np.ndarray:
    """沿每條邊的法線在 ±radius 內搜尋：mode="dark" 取平均灰階最低處（暗格線）；mode="gradient" 取「內側亮、外側暗」的梯度最大處
    （GT 邊的實測位置）。回傳新的 4 點四邊形。"""
    H, W = gray.shape[:2]
    q = np.asarray(quad, np.float32).copy()
    c = q.mean(0)
    offsets = np.arange(-radius, radius + 1e-6, step, dtype=np.float32)
    new_edges = []
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        e = p1 - p0
        L = float(np.linalg.norm(e))
        if L < min_len:
            new_edges.append(0.0)
            continue
        t = e / L
        nrm = np.array([-t[1], t[0]], np.float32)
        if np.dot(nrm, c - p0) > 0:  # 讓法線朝外
            nrm = -nrm
        ts = np.linspace(0.15, 0.85, max(int(L / 2), 6)).astype(np.float32)
        base = p0[None, :] + ts[:, None] * e[None, :]
        prof = []
        for d in offsets:
            pts = base + d * nrm[None, :]
            xs = np.clip(np.round(pts[:, 0]).astype(int), 0, W - 1)
            ys = np.clip(np.round(pts[:, 1]).astype(int), 0, H - 1)
            v = gray[ys, xs].astype(np.float32)
            prof.append(float(v.mean()))
        prof = np.array(prof, np.float32)
        if mode == "dark":
            score = -prof
        else:  # 內側（d−step）亮、外側（d+step）暗 → 差值最大
            score = np.full_like(prof, -1e9)
            score[1:-1] = prof[:-2] - prof[2:]
        # 同分取離原位最近者
        order = np.lexsort((np.abs(offsets), -score))
        new_edges.append(float(offsets[order[0]]))
    # 以位移後的四條直線求交點重建四邊形
    lines = []
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        e = p1 - p0
        L = float(np.linalg.norm(e)) + 1e-6
        t = e / L
        nrm = np.array([-t[1], t[0]], np.float32)
        if np.dot(nrm, c - p0) > 0:
            nrm = -nrm
        lines.append((p0 + new_edges[i] * nrm, t))
    out = np.zeros((4, 2), np.float32)
    for i in range(4):
        (a0, ta), (b0, tb) = lines[i - 1], lines[i]
        A = np.array([[ta[0], -tb[0]], [ta[1], -tb[1]]], np.float32)
        if abs(np.linalg.det(A)) < 1e-6:
            return q
        s = np.linalg.solve(A, (b0 - a0).astype(np.float32))
        out[i] = a0 + s[0] * ta
    return out


def refine_quads(img_bgr: np.ndarray, quads: Sequence[np.ndarray], radius: float = 2.5, mode: str = "gradient") -> List[np.ndarray]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    return [refine_edges(gray, q, radius=radius, mode=mode) for q in quads]
