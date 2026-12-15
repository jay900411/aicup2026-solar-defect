"""多類別偵測器（0=solar_panel、1=異常）的異常信心：只取異常類別的框（低門檻），依 IoU 對應到我們的模組框，
每片模組得到 p_det＝與之 IoU≥0.5 的異常框最高信心（沒有則 0）。輸出格式與 classify_crops 相同的鍵（key → [{obj, p_det}]）。
用法：python -X utf8 src/spkit/det_anomaly.py --weights <mc best.pt> --det <我們的 det json（含 pred）> --image-root <含 train/ 或 test/ 的資料夾> --mod EO --out <p_det.json> [--ironbow lut.json]"""
import argparse, json, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from spkit.eval.kit_metric import to_polygon
from spkit.predict_obb import load_image_for_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--det", required=True); ap.add_argument("--image-root", required=True)
    ap.add_argument("--mod", required=True); ap.add_argument("--out", required=True); ap.add_argument("--ironbow", default=None)
    ap.add_argument("--imgsz", type=int, default=1280); ap.add_argument("--conf", type=float, default=0.05); ap.add_argument("--iou-match", type=float, default=0.5)
    a = ap.parse_args()
    from ultralytics import YOLO
    lut = None
    if a.ironbow:
        from spkit.data.ironbow import IronbowLUT
        lut = IronbowLUT.load(a.ironbow)
    pred = json.load(open(a.det, encoding="utf-8"))["pred"]
    from spkit.yolo_safe import patch_nms_time_limit
    patch_nms_time_limit()  # NMS 時間上限會靜默截斷框，見 spkit/yolo_safe.py
    model = YOLO(a.weights)
    out = {}; n_boxes = 0; n_hit = 0
    keys = list(pred)
    for s in range(0, len(keys), 8):
        chunk = keys[s:s + 8]
        imgs = [load_image_for_model(os.path.join(a.image_root, *k.split("/")), lut) for k in chunk]
        res = model.predict(source=imgs, imgsz=a.imgsz, conf=a.conf, iou=0.6, classes=[1], verbose=False)
        for k, r in zip(chunk, res):
            boxes = [] if r.obb is None or len(r.obb) == 0 else list(zip(r.obb.xyxyxyxy.cpu().numpy(), r.obb.conf.cpu().numpy()))
            n_boxes += len(boxes)
            polys = [(to_polygon(q.tolist()), float(c)) for q, c in boxes]
            items = []
            for i, o in enumerate(pred[k]):
                pm = to_polygon(o["points"]); best = 0.0
                if pm is not None:
                    for pb, c in polys:
                        if pb is None or not pm.intersects(pb):
                            continue
                        inter = pm.intersection(pb).area; iou = inter / (pm.area + pb.area - inter)
                        if iou >= a.iou_match and c > best:
                            best = c
                n_hit += best > 0
                items.append({"obj": i, "p_det": round(best, 5)})
            out[k] = items
    json.dump(out, open(a.out, "w", encoding="utf-8"))
    print(f"[det_anomaly] {a.mod}: images {len(out)} anomaly boxes {n_boxes} modules with p_det>0: {n_hit} | {a.out}")


if __name__ == "__main__":
    main()
