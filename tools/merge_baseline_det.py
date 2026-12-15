#!/usr/bin/env python3
"""把官方教學 baseline 的異常框併入我們的偵測（自動化流程的一個元件）。
baseline＝AI CUP 2026 太陽能板官方教學程式（aicup_tutorial code.zip：PRB-FPN 偵測器＋Qwen2.5-0.5B 根因模型），
本專案在 5090 的 envs\\py312 以官方程式與官方權重重現，輸出 runs\\baseline_ref\\submission.json（見 docs/spec/external-resources.md、docs/ops/reproduce.md）。
做法：
- 每個 baseline 異常框（--label：EO 用 crack、IR 用 hotspot）找 IoU 最高的我們的模組框；IoU ≥ --iou → 該模組 p_det＝1.0（用我們的框幾何）。
- 對不到的 baseline 框以 baseline 原框附加為新物件（p_det＝1.0），避免丟掉 baseline 的召回（例如我們的偵測器漏掉的模組）。
輸出新的 det json（原物件與順序完全不變，新物件附加在每張影像最後）與 pdet json（{key: [{obj, p_det}]}，每個物件一筆），
交給 make_submission 的 --pdet-eo／--pdet-ir（--thr-det-* 0.5）。
用法: python -X utf8 tools/merge_baseline_det.py --det <det_eo.json> --base <baseline submission.json> --label crack --out-det <det_eo_base.json> --out-pdet <pdet_eo_base.json> [--iou 0.3] [--segments <test_segments.json>]"""
import argparse, collections, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.eval.kit_metric import to_polygon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True); ap.add_argument("--base", required=True); ap.add_argument("--label", required=True, choices=("crack", "hotspot"))
    ap.add_argument("--out-det", required=True); ap.add_argument("--out-pdet", required=True)
    ap.add_argument("--iou", type=float, default=0.3); ap.add_argument("--segments", default=None)
    a = ap.parse_args()
    d = json.load(open(a.det, encoding="utf-8")); pred = d["pred"]
    base = json.load(open(a.base, encoding="utf-8"))
    seg_of = {}
    if a.segments:
        for sg in json.load(open(a.segments, encoding="utf-8")):
            for fr in sg["frames"]:
                seg_of[fr] = sg["seg"] if sg["seg"] < 8 else "other"
    new_pred, pdet = {}, {}
    st = collections.Counter(); by_seg = collections.Counter()
    for k, objs in pred.items():
        polys = [to_polygon(o["points"]) for o in objs]
        p = [0.0] * len(objs); extras = []
        sg = seg_of.get(os.path.splitext(os.path.basename(k))[0], "?")
        for b in base.get(k, []):
            if b.get("label") != a.label:
                continue
            pb = to_polygon(b["points"]); best, bi = 0.0, -1
            for i, po in enumerate(polys):
                if po is None or pb is None or not po.intersects(pb):
                    continue
                inter = po.intersection(pb).area; iou = inter / (po.area + pb.area - inter)
                if iou > best:
                    best, bi = iou, i
            band = ">=0.5" if best >= 0.5 else ("0.3-0.5" if best >= 0.3 else "<0.3")
            st[band] += 1
            if best >= a.iou:
                st["mapped"] += 1; st["mapped_dup" if p[bi] == 1.0 else "mapped_new"] += 1; p[bi] = 1.0; by_seg[(sg, "mapped")] += 1
            else:
                extras.append({"label": "solar_panel", "points": b["points"]}); st["added"] += 1; by_seg[(sg, "added")] += 1
        new_pred[k] = list(objs) + extras
        pdet[k] = [{"obj": i, "p_det": v} for i, v in enumerate(p + [1.0] * len(extras))]
    for k in base:
        if k not in pred and any(b.get("label") == a.label for b in base[k]):
            st["base_key_missing_in_det"] += 1
    d["pred"] = new_pred
    d.setdefault("meta", {})["merged_baseline"] = {"base": a.base, "label": a.label, "iou": a.iou, "mapped": st["mapped"], "added": st["added"]}
    json.dump(d, open(a.out_det, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(pdet, open(a.out_pdet, "w", encoding="utf-8"))
    print(f"[merge_baseline] {a.label}: baseline boxes {sum(st[x] for x in ('>=0.5', '0.3-0.5', '<0.3'))} | best IoU >=0.5 {st['>=0.5']}, 0.3-0.5 {st['0.3-0.5']}, <0.3 {st['<0.3']} "
          f"| mapped to our modules {st['mapped']} (new {st['mapped_new']}, same module twice {st['mapped_dup']}) | added as new boxes {st['added']} | missing keys {st['base_key_missing_in_det']}", flush=True)
    if seg_of:
        print("  by segment: " + " ".join(f"{s}:{by_seg[(s, 'mapped')]}m/{by_seg[(s, 'added')]}a" for s in sorted({s for s, _ in by_seg}, key=str)), flush=True)


if __name__ == "__main__":
    main()
