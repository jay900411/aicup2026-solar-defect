#!/usr/bin/env python3
"""分析預測框與 GT 的幾何偏差：配對後的 IoU 分布、面積比（pred/gt）、各邊的外擴/內縮量，以及等比縮放係數掃描對 kit F1 的影響。
用法: python -X utf8 tools/analyze_boxes.py --pred <pred json> --train <.../train> --mod IR [--scales 0.97,1.0,1.03]"""
import argparse, json, os, sys
import numpy as np
from shapely.geometry import Polygon
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.data.labelme import load_train_gt
from spkit.eval.kit_metric import evaluate, match_image


def scale_quad(pts, s):
    p = np.asarray(pts, np.float32); c = p.mean(0)
    return [(float(x), float(y)) for x, y in (c + (p - c) * s)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True); ap.add_argument("--train", required=True); ap.add_argument("--mod", required=True)
    ap.add_argument("--scales", default="0.96,0.98,1.0,1.02,1.04,1.06")
    a = ap.parse_args()
    d = json.load(open(a.pred, encoding="utf-8"))
    pred = d["pred"]
    frames = [os.path.splitext(os.path.basename(k))[0] for k in pred]
    gt = load_train_gt(a.train, frames=frames, modalities=(a.mod,))
    gt_agn = {k: [{"label": "solar_panel", "points": o["points"]} for o in objs] for k, objs in gt.items() if k in pred}
    ious, ratios, n_unmatched_gt, n_unmatched_pred = [], [], 0, 0
    for k in gt_agn:
        g_objs, p_objs = gt_agn[k], pred.get(k, [])
        m = match_image(g_objs, p_objs, "solar_panel")
        mg = {gi for gi, _, _ in m}; mp = {pi for _, pi, _ in m}
        n_unmatched_gt += len(g_objs) - len(mg); n_unmatched_pred += len(p_objs) - len(mp)
        for gi, pi, iou in m:
            ious.append(iou)
            ratios.append(Polygon(p_objs[pi]["points"]).area / Polygon(g_objs[gi]["points"]).area)
    ious, ratios = np.array(ious), np.array(ratios)
    print(f"[match IoU>=0.5] n={len(ious)} unmatched_gt={n_unmatched_gt} unmatched_pred={n_unmatched_pred}")
    print(f"  IoU: mean={ious.mean():.4f} p10={np.percentile(ious,10):.3f} p50={np.percentile(ious,50):.3f} p90={np.percentile(ious,90):.3f}  frac<0.8={(ious<0.8).mean():.3f}")
    print(f"  area ratio pred/gt: mean={ratios.mean():.4f} p10={np.percentile(ratios,10):.3f} p50={np.percentile(ratios,50):.3f} p90={np.percentile(ratios,90):.3f}")
    base = evaluate(gt_agn, pred).per_class["solar_panel"]
    print(f"  kit F1 as-is: {base['F1']:.4f} (R{base['R']:.4f} P{base['P']:.4f})")
    for s in [float(x) for x in a.scales.split(",")]:
        p2 = {k: [{"label": "solar_panel", "points": scale_quad(o["points"], s)} for o in objs] for k, objs in pred.items()}
        v = evaluate(gt_agn, p2).per_class["solar_panel"]
        print(f"  scale x{s:.2f}: F1={v['F1']:.4f} R={v['R']:.4f} P={v['P']:.4f}")


if __name__ == "__main__":
    main()
