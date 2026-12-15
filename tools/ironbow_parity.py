#!/usr/bin/env python3
"""B15 驗證：灰階驗證影像 → Ironbow 上色（含 JPEG）→ 反查轉回灰階，再跑偵測與分類，與原始灰階的分數比較。
用法: python -X utf8 tools/ironbow_parity.py --root <vision 根> --det <best.pt> --cls <best.pt> --tag parity_v1"""
import argparse, os, subprocess, sys


def run(cmd):
    print("[run]", " ".join(cmd[2:5]), "...", flush=True)
    r = subprocess.run(cmd, text=True, capture_output=True, encoding="utf-8", errors="replace")
    keep = [l for l in (r.stdout or "").splitlines() if l.startswith(("[eval", "[best", "[infer", "[crops", "[classify", "[within", "[group"))]
    print("\n".join(keep[-12:]), flush=True)
    if r.returncode != 0:
        print((r.stderr or "")[-3000:], flush=True)
        raise SystemExit("failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--det", required=True); ap.add_argument("--cls", required=True); ap.add_argument("--tag", default="parity_v1")
    a = ap.parse_args()
    R = a.root; py = sys.executable; src = os.path.join(R, "code", "src", "spkit"); tools = os.path.join(R, "code", "tools")
    T = os.path.join(R, "data", "train", "9_16_train_set", "train"); G = os.path.join(R, "data", "supplement", "SolarDefectDataset_supplement", "train_groups.csv")
    lut = os.path.join(R, "data", "derived", "ironbow_lut.json"); out = os.path.join(R, "runs", "pred", a.tag); os.makedirs(out, exist_ok=True)
    image_root = os.path.join(R, "data", "train", "9_16_train_set")
    print("===== 1. G04 保留折（偵測器沒看過），只看偵測 =====", flush=True)
    run([py, "-X", "utf8", os.path.join(src, "predict_obb.py"), "--weights", a.det, "--mod", "IR", "--train", T, "--groups", G, "--fold", "A", "--protocol", "group", "--ironbow", lut, "--simulate-ironbow", "--conf", "0.5", "--refine", "1.5", "--no-snap", "--out", os.path.join(out, "det_foldA_nosnap.json")])
    run([py, "-X", "utf8", os.path.join(src, "predict_obb.py"), "--weights", a.det, "--mod", "IR", "--train", T, "--groups", G, "--fold", "A", "--protocol", "group", "--ironbow", lut, "--simulate-ironbow", "--conf-sweep", "0.5", "--refine", "1.5", "--out", os.path.join(out, "det_foldA.json")])
    print("===== 2. 群組內驗證（密集陣列為主）：偵測＋切片＋分類＋端到端 =====", flush=True)
    det = os.path.join(out, "det_within.json")
    run([py, "-X", "utf8", os.path.join(src, "predict_obb.py"), "--weights", a.det, "--mod", "IR", "--train", T, "--groups", G, "--fold", "A", "--protocol", "within", "--ironbow", lut, "--simulate-ironbow", "--conf-sweep", "0.3", "--refine", "1.5", "--out", det])
    run([py, "-X", "utf8", os.path.join(tools, "build_crops.py"), "--pred", det, "--image-root", image_root, "--mod", "IR", "--out", os.path.join(out, "crops_ir"), "--ironbow", lut, "--simulate-ironbow", "--eo-gt", T])
    run([py, "-X", "utf8", os.path.join(src, "classify_crops.py"), "--weights", a.cls, "--crops", os.path.join(out, "crops_ir"), "--mod", "IR", "--out", os.path.join(out, "cls_ir.json")])
    run([py, "-X", "utf8", os.path.join(src, "eval_pipeline.py"), "--train", T, "--groups", G, "--fold", "A", "--protocol", "within", "--det-ir", det, "--cls-ir", os.path.join(out, "cls_ir.json"), "--sentences", os.path.join(R, "data", "derived", "canonical_sentences.json"), "--clusters", os.path.join(R, "data", "derived", "reason_clusters.json"), "--thr-hotspot", "0.5", "--no-text"])
    print("[reference, original gray] G04 detection F1 0.973 (snap) / 0.935 (no snap); within IR-only SCORE 0.950, hotspot F1 0.939 (refine 0) — note within reference used EO GT counts? no: used 0 (no eo-pred)", flush=True)


if __name__ == "__main__":
    main()
