"""偵測＋分類輸出 → 每個物件的 label 與 reason。驗證（eval_pipeline）與提交（make_submission）共用這一份，確保兩邊邏輯一致。

成因類別的兩種決定方式（cat_mode）：
- "head"：分類器的成因頭在該異常類的類別中取最大。
- "rule"（跨模態規則，預設）：依同一影格的另一模態判斷，符合物理意義且在訓練集約 99% 成立：
    crack  → 同影格 IR 有熱點 = crack_deep（損傷深及導電層、造成發熱）；否則 crack_surface（表層破損、不發熱）
    hotspot→ 同影格 EO 有裂縫 = 由頭在 {hot_panel_broken, hot_cell_crack} 中選；否則在 {hot_hidden_electrical, hot_diode_string} 中選
  只有單一模態時退回 head。
"""
from __future__ import annotations
import os
from typing import Dict, List, Optional

from spkit.text.reason_rules import ALL_CATS, CRACK_CATS, HOTSPOT_CATS

HOT_WITH_CRACK = ("hot_panel_broken", "hot_cell_crack")
HOT_NO_CRACK = ("hot_hidden_electrical", "hot_diode_string")


def frame_of(key: str) -> str:
    return os.path.splitext(os.path.basename(key))[0]


def _labels(det: Dict[str, List[dict]], cls: Optional[Dict[str, List[dict]]], anomaly: str, thr: float,
            pdet: Optional[Dict[str, List[dict]]] = None, thr_det: float = 1.1):
    """回傳 {key: [(label, p_cat or None)]}。異常判定：分類器 p ≥ thr，或（有給 pdet 時）偵測器異常信心 ≥ thr_det。"""
    ai = 1 if anomaly == "hotspot" else 2
    out = {}
    for k, objs in det.items():
        probs = {int(o["obj"]): o for o in (cls or {}).get(k, [])}
        dets = {int(o["obj"]): o["p_det"] for o in (pdet or {}).get(k, [])}
        res = []
        for i, _ in enumerate(objs):
            p = probs.get(i)
            pc = p["p_cls"][ai] if p is not None else 0.0
            if pc >= thr or dets.get(i, 0.0) >= thr_det:
                res.append((anomaly, p["p_cat"] if p is not None else None))
            else:
                res.append(("solar_panel", None))
        out[k] = res
    return out


def _pick(pc, cats):
    if pc is None:
        return cats[0]
    return max(cats, key=lambda c: pc[ALL_CATS.index(c)])


def assemble(det_eo=None, cls_eo=None, det_ir=None, cls_ir=None, sentences=None, thr_hot=0.5, thr_crack=0.5,
             cat_mode="rule", hedge: Optional[Dict[str, str]] = None, round_coords: Optional[int] = None,
             pdet_eo=None, pdet_ir=None, thr_det_crack: float = 1.1, thr_det_hot: float = 1.1,
             rule_cls_ir=None, rule_thr_hot: Optional[float] = None,
             hot_band: Optional[Dict[str, Dict[int, float]]] = None, diode_band_thr: float = 2.5) -> Dict[str, List[dict]]:
    """det_*：{key: [{points}]}（predict_obb 的 pred），cls_*：classify_crops 輸出。回傳 kit 格式 {key: [ {label, points, reason?} ]}。
    hedge：可選的 {類別: 句子} 覆寫（對沖句）。
    rule_cls_ir／rule_thr_hot：裂縫成因規則（同影格是否有熱點）改用這份 IR 分類結果與門檻判斷。規則是在 GT 熱點（高精確率）上驗證的，
    熱點輸出若混入高召回、低精確的候選（例如 relhot 每張影像 top-1），應改用高信心的 CNN 判斷，免得把表層裂縫翻成深層。不給則與熱點輸出相同。
    hot_band／diode_band_thr：{key: {obj: band_ratio}}（spkit.hot_shape）。給了就在「同影格沒有 EO 裂縫」時以形狀規則決定
    旁路二極體（band_ratio ≥ 門檻）或隱裂／電性異常，取代學習式成因頭（成因頭跨航次不可靠）。"""
    lab_eo = _labels(det_eo, cls_eo, "crack", thr_crack, pdet_eo, thr_det_crack) if det_eo is not None else {}
    lab_ir = _labels(det_ir, cls_ir, "hotspot", thr_hot, pdet_ir, thr_det_hot) if det_ir is not None else {}
    eo_has_crack = {frame_of(k): any(l == "crack" for l, _ in v) for k, v in lab_eo.items()}
    if det_ir is not None and (rule_cls_ir is not None or rule_thr_hot is not None):
        lab_ir_rule = _labels(det_ir, rule_cls_ir if rule_cls_ir is not None else cls_ir, "hotspot", rule_thr_hot if rule_thr_hot is not None else thr_hot)
    else:
        lab_ir_rule = lab_ir
    ir_has_hot = {frame_of(k): any(l == "hotspot" for l, _ in v) for k, v in lab_ir_rule.items()}
    sent = dict(sentences or {})
    if hedge:
        sent.update(hedge)
    out = {}
    for det, labs, anomaly in ((det_eo, lab_eo, "crack"), (det_ir, lab_ir, "hotspot")):
        if det is None:
            continue
        for k, objs in det.items():
            fr = frame_of(k)
            res = []
            for j, (o, (label, pc)) in enumerate(zip(objs, labs[k])):
                pts = o["points"]
                if round_coords is not None:
                    pts = [[round(float(x), round_coords), round(float(y), round_coords)] for x, y in pts]
                item = {"label": label, "points": pts}
                if label == "crack":
                    if cat_mode == "rule" and fr in ir_has_hot:
                        cat = "crack_deep" if ir_has_hot[fr] else "crack_surface"
                    else:
                        cat = _pick(pc, CRACK_CATS)
                    item["reason"] = sent[cat]
                    item["cat"] = cat
                elif label == "hotspot":
                    if cat_mode == "rule" and fr in eo_has_crack:
                        b = (hot_band or {}).get(k, {}).get(j) if hot_band is not None else None
                        if not eo_has_crack[fr] and b is not None:
                            cat = "hot_diode_string" if b >= diode_band_thr else "hot_hidden_electrical"
                        else:
                            cat = _pick(pc, HOT_WITH_CRACK if eo_has_crack[fr] else HOT_NO_CRACK)
                    else:
                        cat = _pick(pc, HOTSPOT_CATS)
                    item["reason"] = sent[cat]
                    item["cat"] = cat
                res.append(item)
            out[k] = res
    return out
