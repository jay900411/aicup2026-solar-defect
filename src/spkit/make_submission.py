"""組裝提交檔：偵測預測（predict_obb 輸出）＋ 分類器輸出（classify_crops 輸出）＋ 成因標準句 → kit 格式 submission.json。
用法：python -X utf8 src/spkit/make_submission.py --det-eo <pred_eo.json> --det-ir <pred_ir.json> --cls-eo <cls_eo.json> --cls-ir <cls_ir.json>
      --sentences <canonical_sentences.json> --test-images <test_images.csv> --out <submission.json> [--thr-hotspot 0.5 --thr-crack 0.5]
cls json 格式：{key: [{"obj": i, "p_cls": [p_normal, p_hotspot, p_crack], "p_cat": [...6]}]}（物件順序與 det pred 相同）。
規則：EO 只允許 crack、IR 只允許 hotspot（標註慣例）；異常機率 ≥ 門檻才改標；異常框附該成因類別的標準句。
"""
import argparse, csv, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det-eo", required=True); ap.add_argument("--det-ir", required=True)
    ap.add_argument("--cls-eo"); ap.add_argument("--cls-ir")
    ap.add_argument("--sentences", required=True); ap.add_argument("--test-images", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--thr-hotspot", type=float, default=0.5); ap.add_argument("--thr-crack", type=float, default=0.5)
    ap.add_argument("--cat-mode", default="rule", choices=("rule", "head")); ap.add_argument("--hedge", default=None)
    ap.add_argument("--pdet-eo", default=None); ap.add_argument("--pdet-ir", default=None); ap.add_argument("--thr-det-crack", type=float, default=1.1); ap.add_argument("--thr-det-hot", type=float, default=1.1)
    ap.add_argument("--ir-crops", default=None, help="IR 切片資料夾（build_crops 輸出）；給了就用熱點形狀規則決定二極體 vs 隱裂"); ap.add_argument("--diode-band-thr", type=float, default=2.5)
    ap.add_argument("--rule-cls-ir", default=None, help="裂縫成因規則用的 IR 分類結果（例如合併 relhot 之前的 cls_ir.json）"); ap.add_argument("--rule-thr-hot", type=float, default=None, help="裂縫成因規則用的熱點門檻；不給則同 --thr-hotspot")
    a = ap.parse_args()
    from spkit.assemble import assemble
    import collections
    sent = json.load(open(a.sentences, encoding="utf-8"))
    hedge = json.load(open(a.hedge, encoding="utf-8")) if a.hedge else None
    keys = [r["filename"].strip() for r in csv.DictReader(open(a.test_images, encoding="utf-8-sig"))]
    det_eo = json.load(open(a.det_eo, encoding="utf-8"))["pred"]; det_ir = json.load(open(a.det_ir, encoding="utf-8"))["pred"]
    cls_eo = json.load(open(a.cls_eo, encoding="utf-8")) if a.cls_eo else {}; cls_ir = json.load(open(a.cls_ir, encoding="utf-8")) if a.cls_ir else {}
    pdet_eo = json.load(open(a.pdet_eo, encoding="utf-8")) if a.pdet_eo else None
    pdet_ir = json.load(open(a.pdet_ir, encoding="utf-8")) if a.pdet_ir else None
    rule_cls_ir = json.load(open(a.rule_cls_ir, encoding="utf-8")) if a.rule_cls_ir else None
    hot_band = None
    if a.ir_crops:
        from spkit.hot_shape import band_ratios_for_crops
        hot_band = band_ratios_for_crops(a.ir_crops, "IR")
    pred = assemble(det_eo, cls_eo, det_ir, cls_ir, sent, a.thr_hotspot, a.thr_crack, a.cat_mode, hedge, 1, pdet_eo, pdet_ir, a.thr_det_crack, a.thr_det_hot,
                    rule_cls_ir=rule_cls_ir, rule_thr_hot=a.rule_thr_hot, hot_band=hot_band, diode_band_thr=a.diode_band_thr)
    unknown = [k for k in pred if k not in set(keys)]
    if unknown:
        raise SystemExit(f"key 不在 test_images.csv：{unknown[:3]}")
    sub = {k: [] for k in keys}
    stats = collections.Counter(); cats = collections.Counter()
    for k, objs in pred.items():
        clean = []
        for o in objs:
            item = {"label": o["label"], "points": o["points"]}
            if "reason" in o:
                item["reason"] = o["reason"]; cats[o["cat"]] += 1
            clean.append(item); stats[o["label"]] += 1
        sub[k] = clean
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False, allow_nan=False)
    print(f"[submission] {a.out} images={len(sub)} objects={sum(stats.values())} {dict(stats)} categories={dict(cats)}")


if __name__ == "__main__":
    main()
