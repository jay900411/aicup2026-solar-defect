"""把 labelme 標註轉成 Ultralytics OBB 資料集（類別無關：0 = module）。影像用硬連結（同一磁碟），不複製。
可選：把 IR 訓練影像做 Ironbow 上色→JPEG→反轉 的往返版本一併加入訓練（模擬測試時反轉後的影像）。"""
from __future__ import annotations
import json
import os
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np


def min_area_quad(points: Sequence[Sequence[float]]) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) == 2:
        (x0, y0), (x1, y1) = pts
        return np.array(((x0, y0), (x1, y0), (x1, y1), (x0, y1)), dtype=np.float32)
    if len(pts) == 4:
        return pts
    rect = cv2.minAreaRect(pts)
    return cv2.boxPoints(rect).astype(np.float32)


def write_obb_label(path: str, objs: List[dict], w: int, h: int, class_map: Optional[Dict[str, int]] = None) -> None:
    lines = []
    for o in objs:
        cid = class_map.get(o["label"], 0) if class_map else 0
        q = min_area_quad(o["points"])
        q[:, 0] = np.clip(q[:, 0], 0, w)
        q[:, 1] = np.clip(q[:, 1], 0, h)
        coords = " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in q)
        lines.append(f"{cid} {coords}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


def link_or_copy(src: str, dst: str) -> None:
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except OSError:
        import shutil
        shutil.copy2(src, dst)


def build(train_root: str, modality: str, train_frames: List[str], val_frames: List[str], out_dir: str,
          gt: Dict[str, List[dict]], class_map: Optional[Dict[str, int]] = None, ironbow_lut=None, names=("module",)) -> str:
    """建立 out_dir/{images,labels}/{train,val} 與 data.yaml；回傳 data.yaml 路徑。"""
    from spkit.data.labelme import key_for
    for split, frames in (("train", train_frames), ("val", val_frames)):
        idir = os.path.join(out_dir, "images", split)
        ldir = os.path.join(out_dir, "labels", split)
        os.makedirs(idir, exist_ok=True)
        os.makedirs(ldir, exist_ok=True)
        for fr in frames:
            src = os.path.join(train_root, modality, "image", fr + ".jpg")
            objs = gt[key_for("train", modality, fr)]
            w, h = objs[0]["w"], objs[0]["h"]
            link_or_copy(src, os.path.join(idir, fr + ".jpg"))
            write_obb_label(os.path.join(ldir, fr + ".txt"), objs, w, h, class_map)
            if ironbow_lut is not None and split == "train":
                g = cv2.imread(src, 0)
                g2 = ironbow_lut.to_gray(ironbow_lut.colorize(g, 90))
                cv2.imwrite(os.path.join(idir, fr + "_ib.jpg"), cv2.cvtColor(g2, cv2.COLOR_GRAY2BGR), (cv2.IMWRITE_JPEG_QUALITY, 95))
                write_obb_label(os.path.join(ldir, fr + "_ib.txt"), objs, w, h, class_map)
    yaml_path = os.path.join(out_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {out_dir}\ntrain: images/train\nval: images/val\nnames:\n")
        for i, n in enumerate(names):
            f.write(f"  {i}: {n}\n")
    return yaml_path
