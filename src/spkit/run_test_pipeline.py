"""測試集完整推論 → submission.json → 官方格式檢查（全自動，不碰任何人工修改）。
用法：python -X utf8 src/spkit/run_test_pipeline.py --root <vision 根目錄> --det-eo <best.pt> --det-ir <best.pt> --cls-eo <best.pt> --cls-ir <best.pt>
      --tag <名稱> [--conf-eo 0.3 --conf-ir 0.3 --thr-hotspot 0.5 --thr-crack 0.5] [--no-snap]
輸出：<root>/runs/submit/<tag>/submission.json 與各中間檔；最後印出 kit 檢查結果。"""
import argparse, os, subprocess, sys, json

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd):
    print("[run]", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, text=True, capture_output=True, encoding="utf-8", errors="replace")
    tail = (r.stdout or "")[-1500:]
    print(tail, flush=True)
    if r.returncode != 0:
        print((r.stderr or "")[-3000:], flush=True)
        raise SystemExit(f"step failed: {cmd[1] if len(cmd) > 1 else cmd}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--det-eo", required=True); ap.add_argument("--det-ir", required=True); ap.add_argument("--cls-eo", required=True); ap.add_argument("--cls-ir", required=True)
    ap.add_argument("--conf-eo", type=float, default=0.3); ap.add_argument("--conf-ir", type=float, default=0.3)
    ap.add_argument("--thr-hotspot", type=float, default=0.5); ap.add_argument("--thr-crack", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=1280); ap.add_argument("--no-snap", action="store_true")
    ap.add_argument("--refine-ir", type=float, default=1.5); ap.add_argument("--refine-eo", type=float, default=0.0)
    ap.add_argument("--no-snap-colored", action="store_true"); ap.add_argument("--cat-mode", default="rule")
    ap.add_argument("--small-frac", type=float, default=0.2)
    ap.add_argument("--size-eo", default="80x128", help="EO 切片寬x高，須與 EO 分類器訓練時相同"); ap.add_argument("--size-ir", default="80x128")
    ap.add_argument("--relhot-ir", default=None, help="relhot IR 模型 pkl：每張影像取 p_rel 最高的 k 個且 ≥ 門檻者與 CNN 取聯集"); ap.add_argument("--relhot-k", type=int, default=1); ap.add_argument("--relhot-thr", type=float, default=0.3)
    ap.add_argument("--base-sub", default=None, help="官方教學 baseline 的提交檔（envs\\py312 重現）；其異常框併入我們的偵測（tools/merge_baseline_det.py）")
    ap.add_argument("--base-labels", default="crack,hotspot", help="要併入的 baseline 異常類別，逗號分隔"); ap.add_argument("--base-iou", type=float, default=0.3)
    ap.add_argument("--vlm-eo-pdet", default=None, help="Qwen3-VL 零樣本裂縫分數（tools/vlm_probe.py --mode zs-test 的 pdet_eo_vlm.json）")
    ap.add_argument("--vlm-eo-det", default=None, help="算 --vlm-eo-pdet 時用的 det_eo.json；必須與本次的 det_eo.json 逐位元相同（物件編號才對得上）")
    ap.add_argument("--thr-vlm-crack", type=float, default=None, help="VLM 裂縫分數門檻（≥ 即判裂縫，與 CNN 取聯集）")
    ap.add_argument("--diode-band-thr", type=float, default=None, help="給了就用熱點形狀規則（spkit.hot_shape）決定沒有 EO 裂縫時的二極體 vs 隱裂")
    ap.add_argument("--rule-thr-hot", type=float, default=None, help="裂縫成因規則只看 CNN（合併 relhot 前）熱點機率 ≥ 此值；不給則同最終熱點判定")
    ap.add_argument("--mc-eo", default=None, help="EO 多類別偵測器權重（給 p_det）"); ap.add_argument("--mc-ir", default=None)
    ap.add_argument("--thr-det-crack", type=float, default=1.1); ap.add_argument("--thr-det-hot", type=float, default=1.1)
    a = ap.parse_args()
    py = sys.executable
    R = a.root
    test_root = os.path.join(R, "data", "test", "9_30_test_set")
    test_dir = os.path.join(test_root, "test")
    kit = os.path.join(R, "data", "evaluation_kit", "author-kit_1012")
    out = os.path.join(R, "runs", "submit", a.tag)
    os.makedirs(out, exist_ok=True)
    lut = os.path.join(R, "data", "derived", "ironbow_lut.json")
    sent = os.path.join(R, "data", "derived", "canonical_sentences.json")
    snap = ["--no-snap"] if a.no_snap else []
    # 1. 偵測
    run([py, "-X", "utf8", os.path.join(HERE, "predict_obb.py"), "--weights", a.det_eo, "--mod", "EO", "--test", test_dir, "--conf", str(a.conf_eo), "--imgsz", str(a.imgsz), "--refine", str(a.refine_eo), "--small-frac", str(a.small_frac), "--out", os.path.join(out, "det_eo.json")] + snap)
    run([py, "-X", "utf8", os.path.join(HERE, "predict_obb.py"), "--weights", a.det_ir, "--mod", "IR", "--test", test_dir, "--ironbow", lut, "--conf", str(a.conf_ir), "--imgsz", str(a.imgsz), "--refine", str(a.refine_ir), "--small-frac", str(a.small_frac), "--out", os.path.join(out, "det_ir.json")] + snap + (["--no-snap-colored"] if a.no_snap_colored else []))
    # 2. EO 切片 → 分類 → EO 標籤（給 IR 當跨模態特徵）
    tools = os.path.join(HERE, "..", "..", "tools")
    run([py, "-X", "utf8", os.path.join(tools, "build_crops.py"), "--pred", os.path.join(out, "det_eo.json"), "--image-root", test_root, "--mod", "EO", "--out", os.path.join(out, "crops_eo"), "--size", a.size_eo])
    run([py, "-X", "utf8", os.path.join(HERE, "classify_crops.py"), "--weights", a.cls_eo, "--crops", os.path.join(out, "crops_eo"), "--mod", "EO", "--out", os.path.join(out, "cls_eo.json")])
    det_eo = json.load(open(os.path.join(out, "det_eo.json"), encoding="utf-8"))["pred"]
    cls_eo = json.load(open(os.path.join(out, "cls_eo.json"), encoding="utf-8"))
    eo_labels = {}
    for k, objs in det_eo.items():
        probs = {int(c["obj"]): c["p_cls"] for c in cls_eo.get(k, [])}
        eo_labels[k] = [{"label": ("crack" if probs.get(i, [1, 0, 0])[2] >= a.thr_crack else "solar_panel")} for i in range(len(objs))]
    json.dump(eo_labels, open(os.path.join(out, "eo_labels.json"), "w", encoding="utf-8"))
    # 3. IR 切片（含 EO 裂縫數）→ 分類
    run([py, "-X", "utf8", os.path.join(tools, "build_crops.py"), "--pred", os.path.join(out, "det_ir.json"), "--image-root", test_root, "--mod", "IR", "--out", os.path.join(out, "crops_ir"), "--ironbow", lut, "--eo-pred", os.path.join(out, "eo_labels.json"), "--size", a.size_ir])
    run([py, "-X", "utf8", os.path.join(HERE, "classify_crops.py"), "--weights", a.cls_ir, "--crops", os.path.join(out, "crops_ir"), "--mod", "IR", "--out", os.path.join(out, "cls_ir.json")])
    cls_ir_final = os.path.join(out, "cls_ir.json")
    if a.relhot_ir:  # 3a. relhot（影像內相對溫度）候選與 CNN 取聯集
        run([py, "-X", "utf8", os.path.join(HERE, "relhot.py"), "predict", "--crops", os.path.join(out, "crops_ir"), "--mod", "IR", "--model", a.relhot_ir, "--out", os.path.join(out, "relhot_ir.json")])
        cls_ir_final = os.path.join(out, "cls_ir_merged.json")
        run([py, "-X", "utf8", os.path.join(tools, "merge_relhot.py"), "--cls", os.path.join(out, "cls_ir.json"), "--rel", os.path.join(out, "relhot_ir.json"), "--mod", "IR", "--k", str(a.relhot_k), "--thr", str(a.relhot_thr), "--mode", "or", "--out", cls_ir_final])
    # 3b. 多類別偵測器的異常信心（可選）
    pdet_args = []
    if a.mc_eo:
        run([py, "-X", "utf8", os.path.join(HERE, "det_anomaly.py"), "--weights", a.mc_eo, "--det", os.path.join(out, "det_eo.json"), "--image-root", test_root, "--mod", "EO", "--out", os.path.join(out, "pdet_eo.json")])
        pdet_args += ["--pdet-eo", os.path.join(out, "pdet_eo.json"), "--thr-det-crack", str(a.thr_det_crack)]
    if a.mc_ir:
        run([py, "-X", "utf8", os.path.join(HERE, "det_anomaly.py"), "--weights", a.mc_ir, "--det", os.path.join(out, "det_ir.json"), "--image-root", test_root, "--mod", "IR", "--ironbow", lut, "--out", os.path.join(out, "pdet_ir.json")])
        pdet_args += ["--pdet-ir", os.path.join(out, "pdet_ir.json"), "--thr-det-hot", str(a.thr_det_hot)]
    # 3c. 官方 baseline 的異常框（可選）：對到我們的模組框 → p_det＝1；對不到的以原框附加
    det_eo_final, det_ir_final = os.path.join(out, "det_eo.json"), os.path.join(out, "det_ir.json")
    if a.base_sub:
        if a.mc_eo or a.mc_ir:
            raise SystemExit("--base-sub 不能與 --mc-eo／--mc-ir 同時使用（都走 pdet）")
        labels = [x.strip() for x in a.base_labels.split(",") if x.strip()]
        if "crack" in labels:
            det_eo_final = os.path.join(out, "det_eo_base.json")
            run([py, "-X", "utf8", os.path.join(tools, "merge_baseline_det.py"), "--det", os.path.join(out, "det_eo.json"), "--base", a.base_sub, "--label", "crack", "--iou", str(a.base_iou),
                 "--out-det", det_eo_final, "--out-pdet", os.path.join(out, "pdet_eo_base.json")])
            pdet_args += ["--pdet-eo", os.path.join(out, "pdet_eo_base.json"), "--thr-det-crack", "0.5"]
        if "hotspot" in labels:
            det_ir_final = os.path.join(out, "det_ir_base.json")
            run([py, "-X", "utf8", os.path.join(tools, "merge_baseline_det.py"), "--det", os.path.join(out, "det_ir.json"), "--base", a.base_sub, "--label", "hotspot", "--iou", str(a.base_iou),
                 "--out-det", det_ir_final, "--out-pdet", os.path.join(out, "pdet_ir_base.json")])
            pdet_args += ["--pdet-ir", os.path.join(out, "pdet_ir_base.json"), "--thr-det-hot", "0.5"]
    # 3d. VLM 零樣本裂縫（可選）：先核對偵測框檔相同，再當 pdet 併入
    if a.vlm_eo_pdet:
        import hashlib
        if a.base_sub and "crack" in a.base_labels or a.mc_eo:
            raise SystemExit("--vlm-eo-pdet 不能與 baseline 裂縫或 --mc-eo 同時使用（都走 EO 的 pdet）")
        if a.thr_vlm_crack is None or not a.vlm_eo_det:
            raise SystemExit("--vlm-eo-pdet 需要同時給 --vlm-eo-det 與 --thr-vlm-crack")
        h = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()
        if h(a.vlm_eo_det) != h(os.path.join(out, "det_eo.json")):
            raise SystemExit("VLM 分數是用不同的 det_eo.json 算的，物件編號對不上；請用本次的 det_eo.json 重算（vlm_probe.py --mode zs-test）")
        pdet_args += ["--pdet-eo", a.vlm_eo_pdet, "--thr-det-crack", str(a.thr_vlm_crack)]
        print(f"[vlm] EO 裂縫：VLM 零樣本分數 ≥ {a.thr_vlm_crack} 與 CNN 取聯集（det 檔 md5 相同）", flush=True)
    # 4. 組裝與官方檢查
    sub = os.path.join(out, "submission.json")
    run([py, "-X", "utf8", os.path.join(HERE, "make_submission.py"), "--det-eo", det_eo_final, "--det-ir", det_ir_final, "--cls-eo", os.path.join(out, "cls_eo.json"), "--cls-ir", cls_ir_final, "--sentences", sent, "--test-images", os.path.join(kit, "test_images.csv"), "--out", sub, "--thr-hotspot", str(a.thr_hotspot), "--thr-crack", str(a.thr_crack), "--cat-mode", a.cat_mode] + pdet_args
        + (["--rule-cls-ir", os.path.join(out, "cls_ir.json"), "--rule-thr-hot", str(a.rule_thr_hot)] if a.rule_thr_hot is not None else [])
        + (["--ir-crops", os.path.join(out, "crops_ir"), "--diode-band-thr", str(a.diode_band_thr)] if a.diode_band_thr is not None else []))
    r = subprocess.run([py, "-X", "utf8", os.path.join(kit, "make_submission.py"), "--check", sub, "--test-images", os.path.join(kit, "test_images.csv")], text=True, capture_output=True, encoding="utf-8", errors="replace")
    print("[kit check] exit", r.returncode); print(r.stdout[-2500:]); print(r.stderr[-1000:])
    json.dump(vars(a), open(os.path.join(out, "args.json"), "w", encoding="utf-8"), indent=1)
    print("[done]", sub)


if __name__ == "__main__":
    main()
