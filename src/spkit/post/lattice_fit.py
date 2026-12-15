"""陣列網格擬合（11/13）：同一個陣列的模組大小相同、排列成規則網格；把整個陣列的偵測角點一起擬合成一個投影網格，
再由網格重新產生每片模組的四邊形，用整個陣列平均掉逐框抖動（experiments.md 11/0x：剩餘的框誤差主要是逐框抖動）。

輸出與輸入一對一、順序不變；每個輸出四邊形的角點順序和輸入相同。不屬於任何夠大陣列的框、或擬合後移動過大的框保持原樣。
做法：
1. 晶格向量：每片沿自己短邊／長邊找最近鄰居的中心偏移，取中位數 → u（短邊方向一格）、v（長邊方向一格）。
2. 相鄰：兩片中心差 ≈ ±u 或 ±v（誤差 < tol×格距）就相連；連通成陣列，用廣度優先給整數格點 (a, b)；同一片得到兩個不同座標＝不規則，整個陣列不擬合。
3. 每片的 4 個角點依相對中心在 u、v 方向的正負，對應到 (±, ±)。
4. 擬合：影像點 = H((a ± w/2, b ± h/2))，H 為投影變換（8 參數），w、h 為模組占格距的比例（模組間有縫隙）；
   以 scipy least_squares（soft_l1 穩健損失）最小化所有角點的誤差。
5. 新四邊形的任一角點移動超過短邊的 max_move_frac → 保留原框。
"""
from __future__ import annotations

from collections import deque
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares


def _canon(e: np.ndarray) -> np.ndarray:
    return -e if (e[0] < 0 or (abs(e[0]) < 1e-9 and e[1] < 0)) else e


def _axes(q: np.ndarray):
    e1, e2 = q[1] - q[0], q[2] - q[1]
    if np.linalg.norm(e1) < np.linalg.norm(e2):
        e1, e2 = e2, e1
    L, S = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
    if L < 1e-6 or S < 1e-6:
        return None
    return _canon(e1 / L), _canon(e2 / S), L, S


def lattice_vectors(quads: Sequence[np.ndarray]):
    """回傳 (u, v)：沿模組短邊、長邊方向的一格中心偏移（中位數）；不夠時回傳 None。"""
    c = np.array([np.asarray(q, float).mean(0) for q in quads])
    us, vs = [], []
    for q, ci in zip(quads, c):
        ax = _axes(np.asarray(q, float))
        if ax is None:
            continue
        el, es, L, S = ax
        d = c - ci; pl, ps = d @ el, d @ es
        ms = (np.abs(pl) < 0.3 * S) & (ps > 0.5 * S) & (ps < 2.0 * S)
        ml = (np.abs(ps) < 0.3 * S) & (pl > 0.5 * L) & (pl < 2.0 * L)
        if ms.any():
            us.append(d[np.argmin(np.where(ms, ps, np.inf))])
        if ml.any():
            vs.append(d[np.argmin(np.where(ml, pl, np.inf))])
    if len(us) < 3 or len(vs) < 3:
        return None
    return np.median(np.array(us), 0), np.median(np.array(vs), 0)


def _homog(p: np.ndarray, x: np.ndarray) -> np.ndarray:
    H = np.array([[p[0], p[1], p[2]], [p[3], p[4], p[5]], [p[6], p[7], 1.0]])
    X = np.c_[x, np.ones(len(x))] @ H.T
    return X[:, :2] / X[:, 2:3]


def lattice_fit(quads: Sequence[Sequence[Sequence[float]]], *, min_modules: int = 6, tol: float = 0.35,
                max_move_frac: float = 0.3, loss_scale: float = 1.0) -> Tuple[List[np.ndarray], Dict]:
    Q = [np.asarray(q, float) for q in quads]
    out = [q.copy() for q in Q]
    info = {'arrays': 0, 'fitted_modules': 0, 'kept_moved': 0, 'irregular_arrays': 0}
    if len(Q) < min_modules:
        return out, info
    uv = lattice_vectors(Q)
    if uv is None:
        return out, info
    u, v = uv; nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    c = np.array([q.mean(0) for q in Q])
    steps = ((1, 0, u), (-1, 0, -u), (0, 1, v), (0, -1, -v))
    nbr = [[] for _ in Q]
    for i in range(len(Q)):
        d = c - c[i]
        for da, db, s in steps:
            err = np.linalg.norm(d - s, axis=1)
            j = int(np.argmin(err))
            if j != i and err[j] < tol * min(nu, nv):
                nbr[i].append((j, da, db))
    seen = {}
    for root in range(len(Q)):
        if root in seen:
            continue
        coord = {root: (0, 0)}; dq = deque([root]); bad = False
        while dq:
            i = dq.popleft()
            for j, da, db in nbr[i]:
                cj = (coord[i][0] + da, coord[i][1] + db)
                if j in coord:
                    if coord[j] != cj:
                        bad = True
                    continue
                coord[j] = cj; dq.append(j)
        for i in coord:
            seen[i] = True
        if len(coord) < min_modules:
            continue
        info['arrays'] += 1
        if bad:
            info['irregular_arrays'] += 1
            continue
        idx = sorted(coord)
        uh, vh = u / nu, v / nv
        lat, img, owner = [], [], []
        for i in idx:
            a, b = coord[i]
            r = Q[i] - c[i]
            s_, t_ = np.sign(r @ uh), np.sign(r @ vh)
            if len({(int(x), int(y)) for x, y in zip(s_, t_)}) != 4 or (s_ == 0).any() or (t_ == 0).any():
                continue
            for k in range(4):
                lat.append((a, b, s_[k], t_[k])); img.append(Q[i][k]); owner.append((i, k))
        if len(lat) < 4 * min_modules:
            continue
        lat = np.array(lat, float); img = np.array(img, float)
        # 初值：中心的仿射 + 由平均尺寸估的占比
        A_pts = np.array([coord[i] for i in idx], float)
        X = np.c_[A_pts, np.ones(len(idx))]
        M, *_ = np.linalg.lstsq(X, c[idx], rcond=None)  # 3×2
        sizes = [_axes(Q[i]) for i in idx]
        w0 = float(np.median([s[3] for s in sizes if s])) / nu; h0 = float(np.median([s[2] for s in sizes if s])) / nv
        p0 = np.array([M[0, 0], M[1, 0], M[2, 0], M[0, 1], M[1, 1], M[2, 1], 0.0, 0.0, w0, h0])

        def resid(p):
            xy = np.c_[lat[:, 0] + lat[:, 2] * p[8] / 2, lat[:, 1] + lat[:, 3] * p[9] / 2]
            return (_homog(p[:8], xy) - img).ravel()

        try:
            sol = least_squares(resid, p0, loss='soft_l1', f_scale=loss_scale, max_nfev=2000)
        except Exception:  # noqa: BLE001
            continue
        p = sol.x
        for i in idx:
            a, b = coord[i]
            r = Q[i] - c[i]
            s_, t_ = np.sign(r @ uh), np.sign(r @ vh)
            if len({(int(x), int(y)) for x, y in zip(s_, t_)}) != 4:
                continue
            xy = np.c_[a + s_ * p[8] / 2, b + t_ * p[9] / 2]
            nq = _homog(p[:8], xy)
            ax = _axes(Q[i])
            short = ax[3] if ax else 1.0
            if not np.isfinite(nq).all() or np.max(np.linalg.norm(nq - Q[i], axis=1)) > max_move_frac * short:
                info['kept_moved'] += 1
                continue
            out[i] = nq; info['fitted_modules'] += 1
    return out, info
