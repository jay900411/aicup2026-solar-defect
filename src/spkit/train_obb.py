"""訓練最終偵測器 YOLO11-OBB（類別無關的模組偵測）。用法：
python -X utf8 src/spkit/train_obb.py --data <data.yaml> --name <run> [--model yolo11x-obb.pt] [--imgsz 1280] [--epochs 100] [--batch 8] [--project <runs/det>] [--kv key=value ...]
"""
import argparse
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def parse_kv(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        if v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
        else:
            try:
                out[k] = int(v) if v.lstrip("-").isdigit() else float(v)
            except ValueError:
                out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="yolo11x-obb.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--project", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--kv", nargs="*", default=[])
    ap.add_argument("--resume", default=None, help="從這個 last.pt 續訓（Ultralytics resume，沿用原訓練的全部設定）")
    a = ap.parse_args()
    from ultralytics import YOLO
    extra = parse_kv(a.kv)
    from spkit.yolo_safe import patch_nms_time_limit
    patch_nms_time_limit()  # NMS 時間上限會靜默截斷框，見 spkit/yolo_safe.py
    if a.resume:
        model = YOLO(a.resume)
        print(f"[train_obb] resume from {a.resume}", flush=True)
        res = model.train(resume=True)
    else:
        model = YOLO(a.model)
        print(f"[train_obb] data={a.data} model={a.model} imgsz={a.imgsz} epochs={a.epochs} batch={a.batch} extra={extra}", flush=True)
        res = model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, project=a.project, name=a.name,
                          exist_ok=True, workers=a.workers, plots=False, verbose=True, **extra)
    print("[train_obb] done; save_dir =", getattr(res, "save_dir", None) or getattr(model.trainer, "save_dir", None), flush=True)


if __name__ == "__main__":
    main()
