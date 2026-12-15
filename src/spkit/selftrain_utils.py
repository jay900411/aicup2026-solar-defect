"""沒標註的自適應（11/19 02:23 登記）用的純邏輯：用模型自己的分數挑偽標註、依影格分折（交叉擬合）。"""
from __future__ import annotations

import math
import random
from typing import Dict, Hashable, List, Optional


def _cut(sorted_vals: List[float], k: int) -> Optional[float]:
    """sorted_vals 已依「越前面越該被選」排好；回傳第 k 個的值，若第 k+1 個同分（同分跨過切點）回傳 None 表示要嚴格排除該值。"""
    if k <= 0:
        return None
    return sorted_vals[k - 1]


def pseudo_labels(scores: Dict[Hashable, float], pos_frac: float, neg_frac: float) -> Dict[Hashable, Optional[str]]:
    """分數最高的 pos_frac 標 'hotspot'、最低的 neg_frac 標 'solar_panel'，其餘 None。
    同分剛好跨過切點時，該分數的全部都不標（寧可少標，不依鍵值任意切開）；同一個鍵同時符合兩邊時不標。"""
    keys = list(scores)
    n = len(keys)
    out: Dict[Hashable, Optional[str]] = {k: None for k in keys}
    if n == 0:
        return out
    desc = sorted((scores[k] for k in keys), reverse=True)
    asc = desc[::-1]
    kp, kn = int(math.floor(pos_frac * n + 1e-9)), int(math.floor(neg_frac * n + 1e-9))
    pos, neg = set(), set()
    if kp > 0:
        v = desc[kp - 1]
        straddle = kp < n and desc[kp] == v
        pos = {k for k in keys if (scores[k] > v if straddle else scores[k] >= v)}
    if kn > 0:
        v = asc[kn - 1]
        straddle = kn < n and asc[kn] == v
        neg = {k for k in keys if (scores[k] < v if straddle else scores[k] <= v)}
    for k in keys:
        if k in pos and k not in neg:
            out[k] = 'hotspot'
        elif k in neg and k not in pos:
            out[k] = 'solar_panel'
    return out


def frame_folds(frames: List[str], k: int, seed: int = 0) -> Dict[str, int]:
    """影格分到 k 折：先排序再用固定種子打亂，依序輪流分配（各折數量差 ≤1；和輸入順序無關）。"""
    fr = sorted(set(frames))
    random.Random(seed).shuffle(fr)
    return {f: i % k for i, f in enumerate(fr)}
