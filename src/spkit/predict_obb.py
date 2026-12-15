"""用訓練好的 YOLO11-OBB 對一組影像推論，套塗黑遮罩後處理，輸出 kit 格式的預測（全部標成 solar_panel；類別交給後續分類器），
可選對 fold 驗證集用 kit 指標評分並掃描信心門檻。
用法（驗證）：python -X utf8 src/spkit/predict_obb.py --weights <best.pt> --train <.../train> --groups <csv> --fold A --mod IR --out <runs/pred_ir_foldA.json> [--conf-sweep 0.1,0.2,0.3,0.4,0.5] [--no-snap]
用法（測試）：python -X utf8 src/spkit/predict_obb.py --weights <best.pt> --test <.../test> --mod IR --ironbow <lut.json> --conf 0.3 --out <runs/test_ir.json>
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from spkit.post.mask_snap import snap_quads, refine_quads


def load_image_for_model(path, lut, simulate=False, return_flag=False):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    colored = False
    if simulate and lut is not None:  # B15 驗證：把灰階影像先上色（含 JPEG），模擬測試集的偽彩色
        img = lut.colorize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 90)
    if lut is not None:
        from spkit.data.ironbow import is_colored
        if is_colored(img):
            colored = True
            g = lut.to_gray(img)
            img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    return (img, colored) if return_flag else img


def run_inference(weights, paths, imgsz, lut, batch=8, conf=0.05, iou=0.6, simulate=False):
    """多類別權重也當成類別無關的模組偵測：agnostic_nms 讓同一片模組只留一個框。"""
    from ultralytics import YOLO
    from spkit.yolo_safe import patch_nms_time_limit
    patch_nms_time_limit()
    model = YOLO(weights)
    out = {}
    t = time.time()
    for s in range(0, len(paths), batch):
        chunk = paths[s:s + batch]
        loaded = [load_image_for_model(p, lut, simulate, return_flag=True) for p in chunk]
        imgs = [x[0] for x in loaded]
        results = model.predict(source=imgs, imgsz=imgsz, conf=conf, iou=iou, verbose=False, agnostic_nms=True)
        for p, (img, colored), r in zip(chunk, loaded, results):
            if r.obb is None or len(r.obb) == 0:
                out[p] = {"quads": [], "conf": [], "img": img, "colored": colored}
                continue
            q = r.obb.xyxyxyxy.cpu().numpy().astype(np.float32)
            c = r.obb.conf.cpu().numpy().astype(np.float32)
            out[p] = {"quads": q, "conf": c, "img": img, "colored": colored}
    print(f"[infer] {len(paths)} images in {time.time() - t:.0f}s", flush=True)
    return out


def filter_small(quads, img_shape, frac=0.2, border=3):
    """去掉面積小於該影像模組面積中位數 frac 倍、且不碰影像邊界的框（多半是縫隙裡的誤偵測；碰邊界的可能是被截掉的模組）。"""
    if len(quads) < 3 or frac <= 0:
        return quads
    h, w = img_shape[:2]
    areas = [abs(cv2.contourArea(np.asarray(q, np.float32))) for q in quads]
    med = float(np.median(areas))
    out = []
    for q, ar in zip(quads, areas):
        qq = np.asarray(q, np.float32)
        touches = (qq[:, 0].min() <= border) or (qq[:, 1].min() <= border) or (qq[:, 0].max() >= w - border) or (qq[:, 1].max() >= h - border)
        if ar >= frac * med or touches:
            out.append(q)
    return out


def to_pred(raw, conf_thr, snap, use_contour=True, refine=0.0, snap_colored=True, small_frac=0.0):
    pred = {}
    for p, d in raw.items():
        keep = [i for i, c in enumerate(d["conf"]) if c >= conf_thr]
        quads = [d["quads"][i] for i in keep]
        if small_frac > 0:
            quads = filter_small(quads, d["img"].shape, small_frac)
        if d.get("colored") and not snap_colored:
            pred[p] = [{"label": "solar_panel", "points": [(float(x), float(y)) for x, y in q]} for q in quads]
            continue
        if snap and quads:
            quads, _ = snap_quads(d["img"], quads, use_contour=use_contour)
        elif snap and not quads:
            quads, _ = snap_quads(d["img"], [], use_contour=use_contour)
        if refine > 0 and quads:
            quads = refine_quads(d["img"], quads, radius=refine)
        if small_frac > 0:
            quads = filter_small(quads, d["img"].shape, small_frac)
        pred[p] = [{"label": "solar_panel", "points": [(float(x), float(y)) for x, y in q]} for q in quads]
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--from-raw", default=None, help="重用此 pred json 的 raw 推論結果，只重跑後處理")
    ap.add_argument("--mod", required=True, choices=("EO", "IR"))
    ap.add_argument("--train", default=None)
    ap.add_argument("--groups", default=None)
    ap.add_argument("--fold", default="A")
    ap.add_argument("--protocol", default="group", choices=("group", "within"))
    ap.add_argument("--test", default=None)
    ap.add_argument("--ironbow", default=None)
    ap.add_argument("--simulate-ironbow", action="store_true", help="驗證用：先把灰階影像上色再走反轉流程（需 --ironbow）")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--conf-sweep", default=None)
    ap.add_argument("--no-snap", action="store_true")
    ap.add_argument("--no-contour", action="store_true")
    ap.add_argument("--no-snap-colored", action="store_true", help="偽彩色影像不做遮罩貼齊／精修（只對原生灰階做）")
    ap.add_argument("--small-frac", type=float, default=0.0, help="去掉小於模組面積中位數此倍數且不碰邊界的框；驗證時同時報有／無")
    ap.add_argument("--refine", type=float, default=0.0, help="邊緣精修半徑（px），0 = 不做；驗證時會同時報有／無精修")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lut = None
    if a.ironbow:
        from spkit.data.ironbow import IronbowLUT
        lut = IronbowLUT.load(a.ironbow)
    if a.test:
        img_dir = os.path.join(a.test, a.mod, "image")
        frames = sorted(os.path.splitext(f)[0] for f in os.listdir(img_dir) if f.lower().endswith(".jpg"))
        key_of = lambda fr: f"test/{a.mod}/image/{fr}.jpg"
        gt = None
    else:
        from spkit.data.labelme import load_train_gt
        from spkit.data.splits import load_groups, fold_frames, within_group_split
        g = load_groups(a.groups)
        _, frames = fold_frames(g, a.fold) if a.protocol == "group" else within_group_split(g)
        img_dir = os.path.join(a.train, a.mod, "image")
        key_of = lambda fr: f"train/{a.mod}/image/{fr}.jpg"
        gt = load_train_gt(a.train, frames=frames, modalities=(a.mod,))
    if a.limit:
        frames = frames[:a.limit]
    paths = [os.path.join(img_dir, fr + ".jpg") for fr in frames]
    if a.from_raw:  # 重用先前的推論結果，只重跑後處理
        prev = json.load(open(a.from_raw, encoding="utf-8"))["raw"]
        raw = {}
        for p in paths:
            k = key_of(os.path.splitext(os.path.basename(p))[0])
            d = prev[k]
            img, colored = load_image_for_model(p, lut, a.simulate_ironbow, return_flag=True)
            raw[k] = {"quads": np.asarray(d["quads"], np.float32).reshape(-1, 4, 2), "conf": np.asarray(d["conf"], np.float32), "img": img, "colored": colored}
    else:
        raw = run_inference(a.weights, paths, a.imgsz, lut, simulate=a.simulate_ironbow)
        raw = {key_of(os.path.splitext(os.path.basename(p))[0]): d for p, d in raw.items()}
    thresholds = [float(x) for x in a.conf_sweep.split(",")] if a.conf_sweep else [a.conf]
    best = None
    if gt is not None:
        from spkit.eval.kit_metric import evaluate
        gt_agn = {k: [{"label": "solar_panel", "points": o["points"]} for o in objs] for k, objs in gt.items() if k in raw}
        for thr in thresholds:
            for snap in ((False, True) if not a.no_snap else (False,)):
                for ref in ((0.0, a.refine) if a.refine > 0 else (0.0,)):
                    for sf in ((0.0, a.small_frac) if a.small_frac > 0 else (0.0,)):
                        pred = to_pred(raw, thr, snap, not a.no_contour, ref, not a.no_snap_colored, sf)
                        r = evaluate(gt_agn, pred)
                        v = r.per_class["solar_panel"]
                        print(f"[eval agnostic] conf>={thr:.2f} snap={snap} refine={ref} small={sf} F1={v['F1']:.4f} R={v['R']:.4f} P={v['P']:.4f} n_pred={v['n_pred']} n_gt={v['n_gt']}", flush=True)
                        if best is None or v["F1"] > best[0]:
                            best = (v["F1"], thr, snap, ref, sf)
        print(f"[best] F1={best[0]:.4f} conf>={best[1]:.2f} snap={best[2]} refine={best[3]} small={best[4]}")
        thr, snap, ref, sf = best[1], best[2], best[3], best[4]
    else:
        thr, snap, ref, sf = thresholds[0], not a.no_snap, a.refine, a.small_frac
    pred = to_pred(raw, thr, snap, not a.no_contour, ref, not a.no_snap_colored, sf)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"meta": {"weights": a.weights, "conf": thr, "snap": snap, "refine": ref, "small_frac": sf, "imgsz": a.imgsz, "mod": a.mod},
                   "pred": pred,
                   "raw": {k: {"quads": np.asarray(d["quads"]).reshape(-1, 8).tolist(), "conf": [float(c) for c in d["conf"]], "colored": bool(d.get("colored", False))} for k, d in raw.items()}},
                  f, ensure_ascii=False)
    print("[out]", a.out, "images", len(pred), "objects", sum(len(v) for v in pred.values()))


if __name__ == "__main__":
    main()
