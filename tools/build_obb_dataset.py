#!/usr/bin/env python3
"""建立某模態、某折的 OBB 資料集。
用法: python -I -X utf8 tools/build_obb_dataset.py --train <.../train> --groups <train_groups.csv> --mod IR --fold A --out <derived/obb_IR_foldA> [--ironbow <ironbow_lut.json>] [--protocol group|within]"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.data.labelme import load_train_gt
from spkit.data.splits import load_groups, fold_frames, within_group_split
from spkit.data.obb_dataset import build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--mod", required=True, choices=("EO", "IR"))
    ap.add_argument("--fold", default="A")
    ap.add_argument("--protocol", default="group", choices=("group", "within"))
    ap.add_argument("--val-ratio", type=float, default=0.15, help="within 協定的驗證比例（最終模型用 0.05 只做監看）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ironbow", default=None)
    ap.add_argument("--multiclass", action="store_true", help="多類別：0=solar_panel、1=異常（EO crack／IR hotspot）")
    a = ap.parse_args()
    groups = load_groups(a.groups)
    tr, va = fold_frames(groups, a.fold) if a.protocol == "group" else within_group_split(groups, a.val_ratio)
    gt = load_train_gt(a.train, modalities=(a.mod,))
    lut = None
    if a.ironbow:
        from spkit.data.ironbow import IronbowLUT
        lut = IronbowLUT.load(a.ironbow)
    anomaly = "crack" if a.mod == "EO" else "hotspot"
    class_map = {"solar_panel": 0, anomaly: 1} if a.multiclass else None
    names = ("solar_panel", anomaly) if a.multiclass else ("module",)
    y = build(a.train, a.mod, tr, va, a.out, gt, class_map=class_map, ironbow_lut=lut, names=names)
    n_tr = len(os.listdir(os.path.join(a.out, "images", "train")))
    n_va = len(os.listdir(os.path.join(a.out, "images", "val")))
    print(f"[obb] {a.mod} fold={a.fold} protocol={a.protocol} train_images={n_tr} val_images={n_va} yaml={y}")


if __name__ == "__main__":
    main()
