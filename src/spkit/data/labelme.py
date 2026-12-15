"""讀取官方 labelme 標註成 kit 評分用的 GT 結構。key 形如 train/EO/image/train_0001.jpg（與測試 key 同風格）。"""
from __future__ import annotations
import json
import os
from typing import Dict, List

MODALITIES = ("EO", "IR")


def frame_ids(train_root: str, modality: str = "EO") -> List[str]:
    d = os.path.join(train_root, modality, "label")
    return sorted(os.path.splitext(f)[0] for f in os.listdir(d) if f.endswith(".json"))


def key_for(split: str, modality: str, frame: str) -> str:
    return f"{split}/{modality}/image/{frame}.jpg"


def load_label(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_train_gt(train_root: str, frames=None, modalities=MODALITIES) -> Dict[str, List[dict]]:
    """回傳 {key: [ {label, points, reason, frame, modality, w, h} ]}。"""
    gt: Dict[str, List[dict]] = {}
    for mod in modalities:
        ids = frames if frames is not None else frame_ids(train_root, mod)
        for fr in ids:
            j = load_label(os.path.join(train_root, mod, "label", fr + ".json"))
            objs = []
            for s in j.get("shapes", []):
                objs.append({"label": s["label"], "points": [(float(x), float(y)) for x, y in s["points"]],
                             "reason": s.get("reason"), "frame": fr, "modality": mod,
                             "w": j.get("imageWidth"), "h": j.get("imageHeight")})
            gt[key_for("train", mod, fr)] = objs
    return gt
