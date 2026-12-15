"""逐邊貼齊（11/12）：用塗黑邊界修正模組四邊形，專為密集陣列設計；輸出與輸入一對一、順序不變。

依據（experiments.md 2026-11-12 框幾何稽核）：資料集在模組以外塗黑，非黑區域≈標註框的聯集。
現行 `mask_snap.snap_quads` 在多片相連的區塊用「最近框分區＋最小外接矩形」，沒有透視、也會改變框數；
段 0 偽彩色九成模組都在多片區塊裡。本模組改成逐邊處理：
- 每條邊沿外法線在 ±R 內探測遮罩「由內（非黑）到外（黑）」的 0.5 交界（雙線性內插，次像素）。
- 多數取樣點找得到交界 → 外緣邊：穩健直線擬合交界點，邊移到那條線（可外加 outer_offset 像素）。
- 幾乎找不到交界、且外側仍是非黑（鄰居模組）→ 內部邊：在同區塊找方向平行、法線相對、互相重疊的鄰居邊，
  兩邊都改成中線；找不到鄰居就不動。
- 角點＝相鄰兩邊直線的交點。新四邊形不凸、面積比超出 [area_lo, area_hi]、或角點移動超過短邊的 max_move_frac
  → 退回原四邊形。
- 遮罩先補小洞（模組內 ≤8 的冷像素會在遮罩上挖洞）。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

BLACK_T = 8


def nonblack_mask(img_bgr: np.ndarray, thresh: int = BLACK_T) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    m = (gray > thresh).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def fill_small_holes(mask: np.ndarray, max_area: float) -> np.ndarray:
    """補上完全被非黑包圍、面積不超過 max_area 的黑色小洞；碰到影像邊界的黑區一律不補。"""
    inv = (mask == 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if n <= 1:
        return mask.astype(np.uint8).copy()
    h, w = mask.shape
    x, y, bw, bh, area = stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3], stats[:, 4]
    inner = (x > 0) & (y > 0) & (x + bw < w) & (y + bh < h) & (area <= max_area)
    inner[0] = False  # 標籤 0 是非黑像素
    return (mask.astype(bool) | inner[lab]).astype(np.uint8)


def _edge_frames(q: np.ndarray):
    """四條邊：(起點 a, 終點 b, 單位方向 u, 外法線 n, 長度 L, 中點)。退化回傳 None。"""
    c = q.mean(0)
    out = []
    for j in range(4):
        a, b = q[j], q[(j + 1) % 4]
        d = b - a
        L = float(np.hypot(d[0], d[1]))
        if L < 1e-6:
            return None
        u = d / L
        n = np.array([u[1], -u[0]])
        mid = (a + b) / 2
        if float(np.dot(mid - c, n)) < 0:
            n = -n
        out.append((a, b, u, n, L, mid))
    return out


def _probe(maskf: np.ndarray, a, b, n, R: float, step: float):
    """沿邊取樣，回傳 (找到交界的 t, 交界在法線上的位移 s, 取樣數, 外側是否大致為非黑)。"""
    L = float(np.hypot(*(b - a)))
    K = int(np.clip(L / 2.0, 5, 40))
    ts = np.linspace(0.12, 0.88, K)
    pts = a[None, :] + (b - a)[None, :] * ts[:, None]
    ss = np.arange(-R, R + 1e-9, step)
    X = (pts[:, 0:1] + n[0] * ss[None, :]).astype(np.float32)
    Y = (pts[:, 1:2] + n[1] * ss[None, :]).astype(np.float32)
    v = cv2.remap(maskf, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    inside = v >= 0.5
    cross = inside[:, :-1] & ~inside[:, 1:]
    found_t, found_s = [], []
    for k in range(K):
        idx = np.nonzero(cross[k])[0]
        if idx.size == 0:
            continue
        j = int(idx[np.argmin(np.abs(ss[idx] + step / 2))])
        v0, v1 = float(v[k, j]), float(v[k, j + 1])
        found_t.append(ts[k])
        found_s.append(ss[j] + (v0 - 0.5) / max(v0 - v1, 1e-6) * step)
    outer_half = v[:, ss >= R / 2]
    outside_nonblack = bool(outer_half.size and float(outer_half.mean()) >= 0.5)
    return np.asarray(found_t), np.asarray(found_s), K, outside_nonblack


def _robust_fit(t: np.ndarray, s: np.ndarray, L: float, max_tilt_deg: float = 8.0):
    """s(t)=α+β·t 的穩健擬合；斜率超過 max_tilt_deg 時改用中位數平移。回傳 (α, β, 殘差 RMS)。"""
    A = np.stack([np.ones_like(t), t], 1)
    keep = np.ones(len(t), bool)
    coef = np.array([float(np.median(s)), 0.0])
    for _ in range(4):
        coef, *_ = np.linalg.lstsq(A[keep], s[keep], rcond=None)
        res = np.abs(A @ coef - s)
        mad = float(np.median(res[keep]))
        new = res <= max(3 * 1.4826 * mad, 0.75)
        if new.sum() < max(3, int(0.5 * len(t))) or (new == keep).all():
            break
        keep = new
    if abs(coef[1]) / max(L, 1e-6) > np.tan(np.deg2rad(max_tilt_deg)):
        coef = np.array([float(np.median(s[keep])), 0.0])
    rms = float(np.sqrt(np.mean((A[keep] @ coef - s[keep]) ** 2)))
    return float(coef[0]), float(coef[1]), rms


def _intersect(p1, u1, p2, u2) -> Optional[np.ndarray]:
    cr = u1[0] * u2[1] - u1[1] * u2[0]
    if abs(cr) < np.sin(np.deg2rad(10)):
        return None
    t = ((p2[0] - p1[0]) * u2[1] - (p2[1] - p1[1]) * u2[0]) / cr
    return p1 + t * u1


def _convex(q: np.ndarray) -> bool:
    s = []
    for j in range(4):
        a, b, c = q[j], q[(j + 1) % 4], q[(j + 2) % 4]
        s.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    s = np.asarray(s)
    return bool((s > 0).all() or (s < 0).all())


def edge_snap(img_bgr: Optional[np.ndarray], quads: Sequence, *, mask: Optional[np.ndarray] = None, black_t: int = BLACK_T,
              r_frac: float = 0.12, min_r: float = 3.0, step: float = 0.25, min_keep_frac: float = 0.3,
              hole_frac: float = 0.02, outer_frac: float = 0.6, inner_frac: float = 0.25, outer_offset: float = 0.0,
              use_midline: bool = True, max_move_frac: float = 0.4, area_lo: float = 0.75, area_hi: float = 1.3,
              outer_weight: float = 1.0, midline_weight: float = 1.0
              ) -> Tuple[List[np.ndarray], List[Dict[str, object]]]:
    """回傳 (新四邊形清單, 每個四邊形的處理資訊)；長度與順序同輸入。非四點或退化的框原樣回傳。
    outer_weight／midline_weight：外緣邊、內部邊往量到的位置移動的比例（1＝完全移過去，0.5＝和原邊各半），
    用於邊界本身也有誤差時，依兩者誤差大小加權。"""
    qs = [np.asarray(q, np.float64).reshape(-1, 2) for q in quads]
    out = [q.copy() for q in qs]
    info: List[Dict[str, object]] = [{'status': 'keep', 'edges': ''} for _ in qs]
    if mask is None:
        if img_bgr is None:
            raise ValueError('need img_bgr or mask')
        mask = nonblack_mask(img_bgr, black_t)
    H, W = mask.shape
    valid = [i for i, q in enumerate(qs) if q.shape == (4, 2) and abs(cv2.contourArea(q.astype(np.float32))) > 4.0]
    if not valid:
        return out, info
    med_area = float(np.median([abs(cv2.contourArea(qs[i].astype(np.float32))) for i in valid]))
    m = fill_small_holes(mask, hole_frac * med_area)
    maskf = m.astype(np.float32)
    n_cc, cc = cv2.connectedComponents(m, connectivity=4)

    comp: Dict[int, int] = {}
    for i in valid:
        q = qs[i]
        x0 = int(max(np.floor(q[:, 0].min()) - 2, 0)); y0 = int(max(np.floor(q[:, 1].min()) - 2, 0))
        x1 = int(min(np.ceil(q[:, 0].max()) + 3, W)); y1 = int(min(np.ceil(q[:, 1].max()) + 3, H))
        if x1 <= x0 or y1 <= y0:
            continue
        qm = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(qm, [np.round(q - (x0, y0)).astype(np.int32)], 1)
        area = int(qm.sum())
        if area == 0:
            continue
        ins = (qm > 0) & (m[y0:y1, x0:x1] > 0)
        if ins.sum() / area < min_keep_frac:
            info[i]['status'] = 'keep_black'
            continue
        comp[i] = int(np.bincount(cc[y0:y1, x0:x1][ins], minlength=n_cc)[1:].argmax()) + 1

    frames = {i: _edge_frames(qs[i]) for i in comp}
    by_comp: Dict[int, List[int]] = {}
    for i, c in comp.items():
        if frames[i] is not None:
            by_comp.setdefault(c, []).append(i)
    cent = {i: qs[i].mean(0) for i in comp}
    span = {i: max(f[4] for f in frames[i]) for i in comp if frames[i] is not None}

    for c, mem in by_comp.items():
        for i in mem:
            fr = frames[i]
            short = min(f[4] for f in fr)
            R = max(min_r, r_frac * short)
            lines, kinds = [], []
            for (a, b, u, n, L, mid) in fr:
                ft, fs, K, outside_nb = _probe(maskf, a, b, n, R, step)
                frac = len(ft) / K
                if frac >= outer_frac:
                    al, be, _ = _robust_fit(ft, fs, L)
                    p0 = a + outer_weight * (al + outer_offset) * n
                    p1 = b + outer_weight * (al + be + outer_offset) * n
                    d = p1 - p0
                    lines.append((p0, d / max(np.hypot(*d), 1e-9))); kinds.append('o')
                    continue
                if use_midline and frac <= inner_frac and outside_nb and len(mem) > 1:
                    best = None
                    for jdx in mem:
                        if jdx == i or float(np.hypot(*(cent[jdx] - cent[i]))) > 1.6 * max(span[i], span[jdx]):
                            continue
                        for (a2, b2, u2, n2, L2, mid2) in frames[jdx]:
                            if abs(float(np.dot(u, u2))) < np.cos(np.deg2rad(15)) or float(np.dot(n, n2)) > -np.cos(np.deg2rad(15)):
                                continue
                            dist = float(np.dot(mid2 - mid, n))
                            if abs(dist) > R:
                                continue
                            pa, pb = float(np.dot(a2 - a, u)), float(np.dot(b2 - a, u))
                            ov = min(max(pa, pb), L) - max(min(pa, pb), 0.0)
                            if ov < 0.5 * min(L, L2):
                                continue
                            if best is None or abs(dist) < abs(best[0]):
                                best = (dist, u2)
                    if best is not None:
                        dist, u2 = best
                        uu = u + np.sign(float(np.dot(u, u2))) * u2
                        uu = uu / max(np.hypot(*uu), 1e-9)
                        uu = (1 - midline_weight) * u + midline_weight * uu
                        uu = uu / max(np.hypot(*uu), 1e-9)
                        lines.append((mid + midline_weight * 0.5 * dist * n, uu)); kinds.append('m')
                        continue
                lines.append((a, u)); kinds.append('k')
            info[i]['edges'] = ''.join(kinds)
            if kinds == ['k'] * 4:
                continue
            newq = []
            for j in range(4):
                p = _intersect(lines[j - 1][0], lines[j - 1][1], lines[j][0], lines[j][1])
                newq.append(qs[i][j] if p is None else p)
            newq = np.asarray(newq, np.float64)
            a0 = abs(cv2.contourArea(qs[i].astype(np.float32)))
            a1 = abs(cv2.contourArea(newq.astype(np.float32)))
            move = float(np.max(np.hypot(*(newq - qs[i]).T)))
            if not _convex(newq) or not (area_lo <= a1 / max(a0, 1e-9) <= area_hi) or move > max_move_frac * short:
                info[i]['status'] = 'fallback'
                continue
            newq[:, 0] = np.clip(newq[:, 0], 0, W); newq[:, 1] = np.clip(newq[:, 1], 0, H)
            out[i] = newq
            info[i]['status'] = 'snapped'
    return out, info
