"""驗證切分：協定 1 群組保留（train_groups.csv），協定 2 群組內隨機。"""
from __future__ import annotations
import csv
import random
from typing import Dict, List, Tuple

FOLDS: Dict[str, List[str]] = {
    "A": ["G04"],
    "B": ["G02", "G03"],
    "C": ["G01", "G07", "G05", "G06", "G08", "G09", "G10", "G11", "G12"],
    # 只留出密集陣列、影格很少的三群：偵測器品質接近 fold A，又能在沒看過的密集陣列上誠實評估框幾何（11/16）
    "D": ["G08", "G09", "G12"],
    # G04 和密集三群都留出：每個留出群都有兩個沒看過它的偵測器（G04：A、E；密集：D、E），用來誠實驗證雙偵測器框平均（11/16）
    "E": ["G04", "G08", "G09", "G12"],
}


def load_groups(csv_path: str) -> Dict[str, str]:
    with open(csv_path, encoding="utf-8-sig") as f:
        return {r["frame_id"].strip(): r["group"].strip() for r in csv.DictReader(f)}


def fold_frames(groups: Dict[str, str], fold: str) -> Tuple[List[str], List[str]]:
    """回傳 (train_frames, val_frames)：fold 的群組當驗證，其餘訓練。"""
    val_groups = set(FOLDS[fold])
    frames = sorted(groups)
    val = [f for f in frames if groups[f] in val_groups]
    train = [f for f in frames if groups[f] not in val_groups]
    return train, val


def within_group_split(groups: Dict[str, str], ratio: float = 0.15, seed: int = 0) -> Tuple[List[str], List[str]]:
    """協定 2：每個群組內各抽 ratio 的影格當驗證（樂觀數字，只用來抓 bug）。"""
    rng = random.Random(seed)
    by_g: Dict[str, List[str]] = {}
    for fr, g in groups.items():
        by_g.setdefault(g, []).append(fr)
    train, val = [], []
    for g in sorted(by_g):
        fr = sorted(by_g[g])
        rng.shuffle(fr)
        k = max(1, int(round(len(fr) * ratio))) if len(fr) > 1 else 0
        val += fr[:k]
        train += fr[k:]
    return sorted(train), sorted(val)


def json_fold_split(json_path: str, fold: int) -> Tuple[List[str], List[str]]:
    """以 {frame: fold} 的 JSON（make_subseg.py 產生）切分：該折為驗證，其餘訓練。"""
    import json
    m = json.load(open(json_path, encoding="utf-8"))
    val = sorted(f for f, k in m.items() if int(k) == int(fold))
    train = sorted(f for f, k in m.items() if int(k) != int(fold))
    return train, val
