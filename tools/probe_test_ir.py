#!/usr/bin/env python3
"""測試集 IR 探針：偵測（含 Ironbow 反轉）→ 切片 → 分類，統計彩色與灰階影像的模組數與熱點數，檢查反轉後行為是否一致。
用法: python -X utf8 tools/probe_test_ir.py --root <vision 根> --det <best.pt> --cls <best.pt> --tag probe_ir"""
import argparse, json, os, subprocess, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


def run(cmd):
    print("[run]", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, text=True, capture_output=True, encoding="utf-8", errors="replace")
    print((r.stdout or "")[-1200:], flush=True)
    if r.returncode != 0:
        print((r.stderr or "")[-2500:], flush=True)
        raise SystemExit("failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--det", required=True); ap.add_argument("--cls", required=True); ap.add_argument("--tag", default="probe_ir")
    ap.add_argument("--conf", type=float, default=0.3)
    a = ap.parse_args()
    R = a.root; py = sys.executable; src = os.path.join(R, "code", "src", "spkit"); tools = os.path.join(R, "code", "tools")
    test_root = os.path.join(R, "data", "test", "9_30_test_set"); test_dir = os.path.join(test_root, "test")
    out = os.path.join(R, "runs", "submit", a.tag); os.makedirs(out, exist_ok=True)
    lut = os.path.join(R, "data", "derived", "ironbow_lut.json")
    run([py, "-X", "utf8", os.path.join(src, "predict_obb.py"), "--weights", a.det, "--mod", "IR", "--test", test_dir, "--ironbow", lut, "--conf", str(a.conf), "--out", os.path.join(out, "det_ir.json")])
    run([py, "-X", "utf8", os.path.join(tools, "build_crops.py"), "--pred", os.path.join(out, "det_ir.json"), "--image-root", test_root, "--mod", "IR", "--out", os.path.join(out, "crops_ir"), "--ironbow", lut])
    run([py, "-X", "utf8", os.path.join(src, "classify_crops.py"), "--weights", a.cls, "--crops", os.path.join(out, "crops_ir"), "--mod", "IR", "--out", os.path.join(out, "cls_ir.json")])
    det = json.load(open(os.path.join(out, "det_ir.json"), encoding="utf-8"))["pred"]
    cls = json.load(open(os.path.join(out, "cls_ir.json"), encoding="utf-8"))
    from spkit.data.ironbow import is_colored
    stats = {"colored": {"imgs": 0, "mods": 0, "hot": 0, "hot_imgs": 0}, "gray": {"imgs": 0, "mods": 0, "hot": 0, "hot_imgs": 0}}
    probs_all = []
    for k, objs in det.items():
        img = cv2.imread(os.path.join(test_root, *k.split("/")), cv2.IMREAD_COLOR)
        g = "colored" if is_colored(img) else "gray"
        hot = sum(1 for c in cls.get(k, []) if c["p_cls"][1] >= 0.5)
        probs_all += [c["p_cls"][1] for c in cls.get(k, [])]
        stats[g]["imgs"] += 1; stats[g]["mods"] += len(objs); stats[g]["hot"] += hot; stats[g]["hot_imgs"] += hot > 0
    for g, s in stats.items():
        print(f"[{g}] images={s['imgs']} modules={s['mods']} (per img {s['mods'] / max(s['imgs'], 1):.1f}) hotspots={s['hot']} images_with_hotspot={s['hot_imgs']}")
    p = np.array(probs_all)
    print("[p_hotspot hist]", np.histogram(p, bins=[0, 0.05, 0.2, 0.5, 0.8, 0.95, 1.01])[0].tolist())
    print("[train reference] 1046 imgs: 26257 modules (25.1/img), 444 hotspots in 428 imgs (41%)")


if __name__ == "__main__":
    main()
