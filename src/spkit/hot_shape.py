"""熱點形狀的物理規則：旁路二極體失效會讓一整串電池（模組約 1/3 的條帶）升溫，隱裂／電性異常則是局部熱點。
band_ratio＝把攤平模組（去邊框）沿長邊或短邊切成 3 等份，最熱一份的平均減其他兩份平均，除以模組的穩健離散度（1.4826·MAD＋1）。
訓練 GT（沒有 EO 裂縫的熱點）：二極體 G03 中位數 4.6（31 個中 30 個 ≥1.7）、隱裂 G01/G02 最大 1.30 → 門檻 2.0–3.0 皆可，預設 2.5。"""
from __future__ import annotations
import csv, os
from typing import Dict
import numpy as np


def band_ratio(module_crop: np.ndarray) -> float:
    x = module_crop[8:-8, 6:-6].astype(np.float32)
    med = float(np.median(x)); mad = float(np.median(np.abs(x - med))) * 1.4826 + 1.0
    H, W = x.shape

    def band(t):
        t = np.asarray(t, np.float32); k = int(t.argmax())
        return float((t[k] - np.delete(t, k).mean()) / mad)

    bv = band([x[:, i * W // 3:(i + 1) * W // 3].mean() for i in range(3)])
    bh = band([x[i * H // 3:(i + 1) * H // 3, :].mean() for i in range(3)])
    return max(bv, bh)


def band_ratios_for_crops(crops_dir: str, mod: str = "IR") -> Dict[str, Dict[int, float]]:
    """讀 build_crops 的輸出（manifest＋npy），回傳 {key: {obj: band_ratio}}（只用模組通道）。"""
    rows = list(csv.DictReader(open(os.path.join(crops_dir, f"manifest_{mod}.csv"), encoding="utf-8")))
    arr = np.load(os.path.join(crops_dir, f"crops_{mod}.npy"), mmap_mode="r")
    out: Dict[str, Dict[int, float]] = {}
    for r in rows:
        out.setdefault(r["key"], {})[int(r["obj"])] = band_ratio(arr[int(r["idx"]), 0])
    return out
