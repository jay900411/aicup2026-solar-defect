"""量測用檔案的組裝（11/17）：量公開／私有切分在某航段的比例時，在指定影格裡隨機拿掉一部分正常框（solar_panel）。
官方評分的定位分數逐類計算（spkit.eval.kit_metric.localization_image），拿掉正常框只動正常類；熱點、裂縫、成因句都不受影響。
只用標準函式庫。"""
from __future__ import annotations

import copy
import math
import random
from typing import Dict, Iterable, List, Tuple


def drop_normals(sub: Dict[str, List[dict]], frames: Iterable[str], r: float, seed: int = 0) -> Tuple[Dict[str, List[dict]], List[Tuple[str, int]]]:
    """在 frames 指定的影格裡，每張隨機拿掉 floor(r × 該張正常框數 + 0.5) 個 solar_panel 物件；其他物件與其他影格不動。
    sub：{影像鍵: [物件 dict（label、points、reason?）]}；r ∈ [0, 1]；seed：亂數種子（影格依名稱排序後依序抽，同一種子結果相同）。
    回傳 (new_sub, removed)：new_sub 是深拷貝（底版不變），removed＝[(影像鍵, 底版裡的物件索引)]，依影格、索引排序。
    frames 裡有底版沒有的影格、或 r 不在 [0, 1] → ValueError。"""
    if not (isinstance(r, (int, float)) and 0.0 <= r <= 1.0):
        raise ValueError(f"r must be in [0, 1], got {r!r}")
    targets = sorted(set(frames))
    missing = [k for k in targets if k not in sub]
    if missing:
        raise ValueError(f"{len(missing)} frames not in the base, e.g. {missing[:3]}")
    rng = random.Random(seed)
    new = copy.deepcopy(sub)
    removed: List[Tuple[str, int]] = []
    for k in targets:
        idx = [i for i, o in enumerate(sub[k]) if o.get("label") == "solar_panel"]
        n = int(math.floor(r * len(idx) + 0.5))
        gone = sorted(rng.sample(idx, n))
        drop = set(gone)
        new[k] = [copy.deepcopy(o) for i, o in enumerate(sub[k]) if i not in drop]
        removed += [(k, i) for i in gone]
    return new, removed
