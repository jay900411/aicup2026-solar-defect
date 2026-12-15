"""VLM 當老師的蒸餾（2026-11-17，experiments.md 同日）：段 0 測試切片以 8B VLM（看原色畫面）的熱點機率 s 當軟標籤。
一個切片用兩列表示：熱點列權重 s×k、正常列權重 (1−s)×k，兩列共用陣列裡同一個索引；取樣權重乘上 w 後，
兩列加起來的期望損失＝軟標籤交叉熵。不含任何排行榜資訊；屬於可關閉、可重產、會揭露的無標註自動處理。"""
import math
from typing import Dict, List, Tuple


def select_extra_rows(extra_rows: List[dict], fold_of: Dict[str, int], holdout, clusters) -> List[dict]:
    """交叉擬合用：回傳可以進訓練的段 0 列。
    fold_of：{影像鍵: 折}（例如 seg0_folds_spectral4.json）；holdout：保留折的集合；clusters：[[[影像鍵, 物件序], ...], ...]（重拍群集）。
    排除：沒有折的影格、保留折的影格、以及和保留折任一觀測同一群集（同一片實體模組）的觀測。"""
    hold = set(holdout)
    hold_keys = {k for k, f in fold_of.items() if f in hold}
    purge = set()
    for c in clusters:
        members = [(k, int(i)) for k, i in c]
        if any(k in hold_keys for k, _ in members):
            purge.update(members)
    out = []
    for r in extra_rows:
        k = r["key"]
        if k not in fold_of or k in hold_keys or (k, int(r["obj"])) in purge:
            continue
        out.append(r)
    return out


def merge_distill_rows(base_rows: List[dict], base_n: int, extra_rows: List[dict], scores: Dict[Tuple[str, int], float],
                       k: float = 1.0) -> Tuple[List[dict], List[int]]:
    """base_rows：訓練清單列（manifest 的 dict，值是字串）；base_n：base 陣列的列數（新陣列裡 extra 從 base_n 開始接）。
    extra_rows：測試切片清單列，只用 (key, obj) 有分數的；scores：{(key, obj: int): s}，s ∈ [0, 1]；k：段 0 列的整體權重倍數（>0）。
    回傳 (rows, src_idx)：
      rows＝base 列（w=''：不帶權重，訓練時照原本的類別加權；其餘不變）＋每個有分數的 extra 切片兩列（label 熱點／正常、w＝s×k／(1−s)×k、group＝'SEG0'、cat 留空、idx＝新索引）；
      src_idx＝依新索引順序，要從 extra 陣列複製的原 idx（int）。"""
    if not (isinstance(k, (int, float)) and math.isfinite(k) and k > 0):
        raise ValueError(f"k must be a finite positive number, got {k!r}")
    rows = []
    for r in base_rows:
        rr = dict(r)
        rr["w"] = ""  # 帶 w 的列在 train_cls 不套類別放大；base 是真標註，要照原本的加權
        rows.append(rr)
    src_idx: List[int] = []
    for r in extra_rows:
        key = (r["key"], int(r["obj"]))
        if key not in scores:
            continue
        s = float(scores[key])
        if not (math.isfinite(s) and 0.0 <= s <= 1.0):
            raise ValueError(f"score must be in [0, 1], got {s!r} for {key}")
        new_idx = base_n + len(src_idx)
        src_idx.append(int(r["idx"]))
        for label, w in (("hotspot", s * k), ("solar_panel", (1.0 - s) * k)):
            rr = dict(r)
            rr.update(idx=str(new_idx), group="SEG0", label=label, cat="", w=f"{w:.6g}")
            rows.append(rr)
    return rows, src_idx
