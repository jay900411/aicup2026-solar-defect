#!/usr/bin/env python3
"""群組內驗證的雙模態完整鏈：（可選）EO 偵測 → 兩模態切片＋分類 → eval_pipeline。
用法: python -X utf8 tools/eval_within_chain.py --root <vision 根> --det-eo-weights <best.pt> --det-ir-json <ir pred json> --cls-eo <best.pt> --cls-ir <best.pt> --tag within_v1 [--protocol within] [--fold A]"""
import argparse, json, os, subprocess, sys


def run(cmd):
    print("[run]", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, text=True, capture_output=True, encoding="utf-8", errors="replace")
    print((r.stdout or "")[-2500:], flush=True)
    if r.returncode != 0:
        print((r.stderr or "")[-3000:], flush=True)
        raise SystemExit("failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--det-eo-weights"); ap.add_argument("--det-eo-json"); ap.add_argument("--det-ir-json", required=True)
    ap.add_argument("--cls-eo", required=True); ap.add_argument("--cls-ir", required=True)
    ap.add_argument("--protocol", default="within"); ap.add_argument("--fold", default="A"); ap.add_argument("--refine-eo", type=float, default=0.0)
    a = ap.parse_args()
    R = a.root; py = sys.executable; src = os.path.join(R, "code", "src", "spkit"); tools = os.path.join(R, "code", "tools")
    T = os.path.join(R, "data", "train", "9_16_train_set", "train"); G = os.path.join(R, "data", "supplement", "SolarDefectDataset_supplement", "train_groups.csv")
    out = os.path.join(R, "runs", "pred", a.tag); os.makedirs(out, exist_ok=True)
    det_eo = a.det_eo_json or os.path.join(out, "det_eo.json")
    if not a.det_eo_json:
        run([py, "-X", "utf8", os.path.join(src, "predict_obb.py"), "--weights", a.det_eo_weights, "--mod", "EO", "--train", T, "--groups", G, "--fold", a.fold, "--protocol", a.protocol, "--conf-sweep", "0.3,0.5", "--refine", str(a.refine_eo), "--out", det_eo])
    image_root = os.path.join(R, "data", "train", "9_16_train_set")
    run([py, "-X", "utf8", os.path.join(tools, "build_crops.py"), "--pred", det_eo, "--image-root", image_root, "--mod", "EO", "--out", os.path.join(out, "crops_eo")])
    run([py, "-X", "utf8", os.path.join(src, "classify_crops.py"), "--weights", a.cls_eo, "--crops", os.path.join(out, "crops_eo"), "--mod", "EO", "--out", os.path.join(out, "cls_eo.json")])
    # EO 標籤 → IR 的跨模態特徵（用預測，不用 GT）
    d = json.load(open(det_eo, encoding="utf-8"))["pred"]; c = json.load(open(os.path.join(out, "cls_eo.json"), encoding="utf-8"))
    eo_labels = {k: [{"label": ("crack" if {int(x["obj"]): x["p_cls"] for x in c.get(k, [])}.get(i, [1, 0, 0])[2] >= 0.5 else "solar_panel")} for i in range(len(objs))] for k, objs in d.items()}
    json.dump(eo_labels, open(os.path.join(out, "eo_labels.json"), "w", encoding="utf-8"))
    run([py, "-X", "utf8", os.path.join(tools, "build_crops.py"), "--pred", a.det_ir_json, "--image-root", image_root, "--mod", "IR", "--out", os.path.join(out, "crops_ir"), "--eo-pred", os.path.join(out, "eo_labels.json")])
    run([py, "-X", "utf8", os.path.join(src, "classify_crops.py"), "--weights", a.cls_ir, "--crops", os.path.join(out, "crops_ir"), "--mod", "IR", "--out", os.path.join(out, "cls_ir.json")])
    run([py, "-X", "utf8", os.path.join(src, "eval_pipeline.py"), "--train", T, "--groups", G, "--fold", a.fold, "--protocol", a.protocol, "--det-ir", a.det_ir_json, "--cls-ir", os.path.join(out, "cls_ir.json"), "--det-eo", det_eo, "--cls-eo", os.path.join(out, "cls_eo.json"), "--sentences", os.path.join(R, "data", "derived", "canonical_sentences.json"), "--clusters", os.path.join(R, "data", "derived", "reason_clusters.json"), "--sweep"])


if __name__ == "__main__":
    main()
