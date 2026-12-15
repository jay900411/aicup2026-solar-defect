#!/usr/bin/env python3
"""多類別偵測器的異常判斷品質：在該資料集的監看影格（images/val，偵測器沒訓練過）上，以 GT 模組框為單位，
p_det＝與 GT 模組 IoU≥0.5 的異常框最高信心；在不同門檻報異常類的 P／R／F1。
用法: python -X utf8 tools/eval_pdet_val.py --weights <mc best.pt> --dataset <derived/obb_EO_all_mc> --train <.../train> --mod EO [--ironbow lut]"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.data.labelme import load_train_gt, key_for
from spkit.eval.kit_metric import to_polygon
from spkit.predict_obb import load_image_for_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--dataset", required=True); ap.add_argument("--train", required=True)
    ap.add_argument("--mod", required=True); ap.add_argument("--ironbow", default=None); ap.add_argument("--imgsz", type=int, default=1280)
    a = ap.parse_args()
    from ultralytics import YOLO
    lut = None
    if a.ironbow:
        from spkit.data.ironbow import IronbowLUT
        lut = IronbowLUT.load(a.ironbow)
    frames = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(a.dataset, "images", "val")) if f.endswith(".jpg") and "_ib" not in f)
    gt = load_train_gt(a.train, frames=frames, modalities=(a.mod,))
    anomaly = "crack" if a.mod == "EO" else "hotspot"
    from spkit.yolo_safe import patch_nms_time_limit
    patch_nms_time_limit()  # NMS 時間上限會靜默截斷框，見 spkit/yolo_safe.py
    model = YOLO(a.weights)
    P, Y = [], []
    for fr in frames:
        img = load_image_for_model(os.path.join(a.train, a.mod, "image", fr + ".jpg"), lut)
        r = model.predict(source=[img], imgsz=a.imgsz, conf=0.05, iou=0.6, classes=[1], verbose=False)[0]
        boxes = [] if r.obb is None or len(r.obb) == 0 else [(to_polygon(q.tolist()), float(c)) for q, c in zip(r.obb.xyxyxyxy.cpu().numpy(), r.obb.conf.cpu().numpy())]
        for o in gt[key_for("train", a.mod, fr)]:
            pm = to_polygon(o["points"]); best = 0.0
            for pb, c in boxes:
                if pm is None or pb is None or not pm.intersects(pb):
                    continue
                inter = pm.intersection(pb).area; iou = inter / (pm.area + pb.area - inter)
                if iou >= 0.5:
                    best = max(best, c)
            P.append(best); Y.append(o["label"] == anomaly)
    P, Y = np.array(P), np.array(Y)
    print(f"[{a.mod} mc val] frames {len(frames)} modules {len(Y)} {anomaly} {int(Y.sum())}")
    for t in (0.1, 0.25, 0.4, 0.5, 0.6, 0.75):
        pr = P >= t; tp = int((pr & Y).sum()); fp = int((pr & ~Y).sum()); fn = int((~pr & Y).sum())
        p = tp / (tp + fp) if tp + fp else 0; rr = tp / (tp + fn) if tp + fn else 0
        print(f"  thr {t}: P {p:.3f} R {rr:.3f} F1 {2*p*rr/(p+rr) if p+rr else 0:.3f} (tp {tp} fp {fp} fn {fn})")


if __name__ == "__main__":
    main()
