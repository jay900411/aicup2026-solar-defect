"""端到端驗證（B16/B17）：偵測預測 + 分類輸出 + 標準句 → 完整 kit 分數（F1_TIoU、代理 F1_TEXT、總分），在某個 fold 的驗證影格上。
用法：python -X utf8 src/spkit/eval_pipeline.py --train <.../train> --groups <csv> --fold A --det-ir <pred_ir.json> --cls-ir <cls_ir.json>
      [--det-eo <pred_eo.json> --cls-eo <cls_eo.json>] --sentences <canonical_sentences.json> --clusters <reason_clusters.json>
      [--thr-hotspot 0.5 --thr-crack 0.5] [--sweep] [--no-text]
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from spkit.data.labelme import load_train_gt
from spkit.data.splits import load_groups, fold_frames, within_group_split
from spkit.eval.kit_metric import evaluate, BertScoreScorer
from spkit.text.reason_rules import reason_category
from spkit.assemble import assemble


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--groups", required=True); ap.add_argument("--fold", default="A"); ap.add_argument("--protocol", default="group", choices=("group", "within"))
    ap.add_argument("--det-ir"); ap.add_argument("--cls-ir"); ap.add_argument("--det-eo"); ap.add_argument("--cls-eo")
    ap.add_argument("--sentences", required=True); ap.add_argument("--clusters", required=True)
    ap.add_argument("--thr-hotspot", type=float, default=0.5); ap.add_argument("--thr-crack", type=float, default=0.5)
    ap.add_argument("--sweep", action="store_true"); ap.add_argument("--no-text", action="store_true")
    ap.add_argument("--cat-mode", default="rule", choices=("rule", "head")); ap.add_argument("--hedge", default=None, help="對沖句 json：{類別: 句子}")
    ap.add_argument("--pdet-eo", default=None); ap.add_argument("--pdet-ir", default=None); ap.add_argument("--thr-det-crack", type=float, default=1.1); ap.add_argument("--thr-det-hot", type=float, default=1.1)
    a = ap.parse_args()
    g = load_groups(a.groups)
    _, va = fold_frames(g, a.fold) if a.protocol == "group" else within_group_split(g)
    mods = [m for m, d in (("IR", a.det_ir), ("EO", a.det_eo)) if d]
    gt = load_train_gt(a.train, frames=va, modalities=tuple(mods))
    sent = json.load(open(a.sentences, encoding="utf-8"))
    clusters = json.load(open(a.clusters, encoding="utf-8"))
    refs = {c: [x["text"] for x in clusters[c]["sentences"]] for c in clusters}
    scorer = None if a.no_text else BertScoreScorer(device="cuda")
    gt_cat = lambda k, g: reason_category(g["label"], g["reason"]) if g["label"] in ("hotspot", "crack") else None
    dets = {m: json.load(open(p, encoding="utf-8"))["pred"] for m, p in (("IR", a.det_ir), ("EO", a.det_eo)) if p}
    clss = {m: (json.load(open(p, encoding="utf-8")) if p else None) for m, p in (("IR", a.cls_ir), ("EO", a.cls_eo))}
    keys = [k for k in gt if any(k.startswith(f"train/{m}/") for m in mods)]
    grid = [(a.thr_hotspot, a.thr_crack)] if not a.sweep else [(h, c) for h in (0.3, 0.5, 0.7, 0.85) for c in (0.3, 0.5, 0.7, 0.85)]
    best = None
    for th, tc in grid:
        hedge = json.load(open(a.hedge, encoding="utf-8")) if a.hedge else None
        pdet_eo = json.load(open(a.pdet_eo, encoding="utf-8")) if a.pdet_eo else None
        pdet_ir = json.load(open(a.pdet_ir, encoding="utf-8")) if a.pdet_ir else None
        pred = assemble(dets.get("EO"), clss.get("EO"), dets.get("IR"), clss.get("IR"), sent, th, tc, a.cat_mode, hedge, None, pdet_eo, pdet_ir, a.thr_det_crack, a.thr_det_hot)
        r = evaluate(gt, pred, keys=keys, gt_category=None if a.no_text else gt_cat, references=refs, text_scorer=scorer)
        pc = " ".join(f"{c}={v['F1']:.4f}(R{v['R']:.3f}/P{v['P']:.3f},n={v['n_pred']}/{v['n_gt']})" for c, v in r.per_class.items() if v["n_gt"] + v["n_pred"] > 0)
        td = r.text_detail
        tdesc = "" if a.no_text else f" | text raw={td.get('raw', 0):.3f} m={ {k: round(v, 3) if v is not None else None for k, v in td.get('m', {}).items()} } matched={td.get('n_matched_per_cat', {})}"
        print(f"[{a.protocol} {a.fold} cat={a.cat_mode}] thr_hot={th} thr_crack={tc} SCORE={r.score:.4f} F1_TIoU={r.f1_tiou:.4f} F1_TEXT={r.f1_text:.4f} | {pc}{tdesc}", flush=True)
        if best is None or r.score > best[0]:
            best = (r.score, th, tc)
    print(f"[best] score={best[0]:.4f} thr_hot={best[1]} thr_crack={best[2]}")


if __name__ == "__main__":
    main()
