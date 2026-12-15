"""VLM 困難負例微調（11/25 v3b）的抽樣與加權，純 Python、可單元測試。

- split_by_groups：依航次切訓練／留出；留出航次一列都不進訓練。
- hard_negative_ids：困難負例＝原模型零樣本在「訓練航次」的正常板子上說「是」（z≥z_min）的那些。
- epoch_samples：每個 epoch 的樣本與損失權重。
  - ctrl：負例從訓練正常板子隨機抽 n_neg 個，權重都是 1。這是 11/12 的配方。
  - hn：困難負例全部放進來（超過預算就抽 n_neg 個），其餘補隨機正常。
    困難負例的權重是其他負例的 hn_weight 倍，負例總權重固定為 n_neg，和 ctrl 相同。
  - 兩組只差負例的組成與相對權重，不改變熱點對正常的總權重比。
"""
from typing import Dict, Iterable, List, Sequence, Set, Tuple


def split_by_groups(items: Iterable[Dict], holdout_groups: Sequence[str]) -> Tuple[List[Dict], List[Dict]]:
    items = list(items)
    hold = set(holdout_groups)
    present = {x["g"] for x in items}
    missing = hold - present
    if missing:
        raise ValueError(f"holdout groups not present in items: {sorted(missing)}")
    return [x for x in items if x["g"] not in hold], [x for x in items if x["g"] in hold]


def hard_negative_ids(mining_rows: Iterable[Sequence], train_groups: Set[str], z_min: float = 0.0) -> Set[str]:
    """mining_rows：[航次, 類型, 影像鍵, 物件序, 縮放, z]；回傳 '影像鍵|物件序' 的集合。"""
    out = set()
    for g, kind, key, obj, _s, z in mining_rows:
        if kind == "normal" and g in train_groups and float(z) >= z_min:
            out.add(f"{key}|{int(obj)}")
    return out


def balanced_positive_sample(pos: Sequence[str], ent_of: Dict[str, str], n: int, rng) -> List[str]:
    """實體平衡（11/25 v3b 強版本）：每片實體被抽中的機率相同，實體內各列再均分；有放回抽 n 個。
    ent_of：{樣本編號: 實體編號}；有正例找不到實體就報錯（不默默當成自己一片）。"""
    pos = list(pos)
    missing = [p for p in pos if p not in ent_of]
    if missing:
        raise ValueError(f"{len(missing)} positives have no entity, e.g. {missing[:3]}")
    by: Dict[str, List[str]] = {}
    for p in pos:
        by.setdefault(ent_of[p], []).append(p)
    ents = sorted(by)
    out = []
    for _ in range(n):
        rows = by[ents[rng.randrange(len(ents))]]
        out.append(rows[rng.randrange(len(rows))])
    return out


def epoch_samples(pos: Sequence[str], neg_pool: Sequence[str], hard: Set[str], n_neg: int, arm: str, hn_weight: float, rng) -> List[Tuple[str, int, float]]:
    """回傳 [(樣本編號, 標籤 1/0, 損失權重)]；熱點權重恆為 1，負例權重總和恆為 n_neg。"""
    if arm not in ("ctrl", "hn"):
        raise ValueError(f"unknown arm {arm!r}")
    pool = list(neg_pool)
    pool_set = set(pool)
    if not set(hard) <= pool_set:
        raise ValueError("hard negatives must be a subset of the negative pool")
    if n_neg > len(pool):
        raise ValueError(f"negative budget {n_neg} exceeds pool size {len(pool)}")
    if not (hn_weight > 0):
        raise ValueError("hn_weight must be positive")
    out = [(p, 1, 1.0) for p in pos]
    if arm == "ctrl":
        return out + [(n, 0, 1.0) for n in rng.sample(pool, n_neg)]
    hard_sorted = sorted(hard)
    if len(hard_sorted) >= n_neg:
        chosen_hard = rng.sample(hard_sorted, n_neg)
        chosen_other: List[str] = []
    else:
        chosen_hard = hard_sorted
        rest = [n for n in pool if n not in hard]
        chosen_other = rng.sample(rest, n_neg - len(chosen_hard))
    c = n_neg / (hn_weight * len(chosen_hard) + len(chosen_other))
    return out + [(n, 0, hn_weight * c) for n in chosen_hard] + [(n, 0, c) for n in chosen_other]
