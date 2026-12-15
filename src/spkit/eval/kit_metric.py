"""官方 evaluation kit（author-kit_1012 README 第 5–7 節）的本地實作。

與 kit 一致的規則：
- points 2 點 = 軸對齊矩形；3 點以上依序連成多邊形；shapely 判定不合法則 buffer(0)；面積 0 = 無效多邊形（計入分母、不重疊、不配對）。
- 定位（第 5 節）：r(g) = IoU(g,p*) × 交集/面積(g)，p* 為與 g 交集面積最大的同類預測（同分取提交檔較前者）；
  s(p) = IoU(p,g*) × (1 − o)，g* 為與 p 交集最大的同類 GT，o = p 落在其他同類 GT 內但不在 g* 內的面積 / p 面積；
  多個預測對到同一 g* 只保留 s 最高者（同分取較前者），其餘記 0 仍計入分母；
  R_c = Σr / #GT_c、P_c = Σs / #pred_c（含無效與重複）、F1_c 調和；F1_TIoU = 對「有 GT 或有預測」的類別取 F1_c 平均。
- 配對（第 6 節）：同影像同類、IoU ≥ 0.5、依 IoU 降序（同分依 GT 序、再預測序）貪婪一對一；只有異常類配對。
- 文字（第 7 節）：配對成功的 GT 取 s = max_ref BERTScore-F1（reason 空白 → 0）；每個成因類別平均 m_k；
  G 中任一類別無配對或 m_k ≤ 0 → raw 0，否則調和平均；F1_TEXT = clip((raw − 0.30)/0.40, 0, 1)。
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

CLASSES = ("solar_panel", "hotspot", "crack")
ANOMALY = ("hotspot", "crack")


def to_polygon(points: Sequence[Sequence[float]]):
    """依 kit 規則把 points 轉成 shapely 幾何；無效（面積 0）回傳 None。"""
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) < 2:
        return None
    if len(pts) == 2:
        (x0, y0), (x1, y1) = pts
        poly = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    else:
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
    if poly.is_empty or poly.area <= 0:
        return None
    return poly


def _iou(a, b, inter: float) -> float:
    u = a.area + b.area - inter
    return inter / u if u > 0 else 0.0


@dataclass
class ClassAccum:
    r_sum: float = 0.0
    n_gt: int = 0
    s_sum: float = 0.0
    n_pred: int = 0

    def recall(self) -> float:
        return self.r_sum / self.n_gt if self.n_gt else 0.0

    def precision(self) -> float:
        return self.s_sum / self.n_pred if self.n_pred else 0.0

    def f1(self) -> float:
        R, P = self.recall(), self.precision()
        return 2 * R * P / (R + P) if (R + P) > 0 else 0.0


def localization_image(gts: List[dict], preds: List[dict], cls: str, acc: ClassAccum) -> None:
    """對單張影像、單一類別累加 r(g) 與 s(p)。gts/preds 元素需有 'label' 與 'points'。"""
    g_polys = [to_polygon(g["points"]) for g in gts if g["label"] == cls]
    p_polys = [to_polygon(p["points"]) for p in preds if p["label"] == cls]
    acc.n_gt += len(g_polys)
    acc.n_pred += len(p_polys)
    if not g_polys or not p_polys:
        return
    inter = [[0.0] * len(p_polys) for _ in g_polys]
    valid_p = [(pi, p) for pi, p in enumerate(p_polys) if p is not None]
    if valid_p:
        tree = STRtree([p for _, p in valid_p])
        for gi, g in enumerate(g_polys):
            if g is None:
                continue
            for j in tree.query(g, predicate="intersects"):
                pi, p = valid_p[int(j)]
                inter[gi][pi] = g.intersection(p).area
    for gi, g in enumerate(g_polys):
        if g is None:
            continue
        best, best_i = 0.0, -1
        for pi in range(len(p_polys)):
            if inter[gi][pi] > best:
                best, best_i = inter[gi][pi], pi
        if best_i < 0 or best <= 0:
            continue
        p = p_polys[best_i]
        acc.r_sum += _iou(g, p, best) * (best / g.area)
    s_vals = [0.0] * len(p_polys)
    assigned = [-1] * len(p_polys)
    for pi, p in enumerate(p_polys):
        if p is None:
            continue
        best, best_g = 0.0, -1
        for gi in range(len(g_polys)):
            if inter[gi][pi] > best:
                best, best_g = inter[gi][pi], gi
        if best_g < 0 or best <= 0:
            continue
        g = g_polys[best_g]
        others = [gg for gi, gg in enumerate(g_polys) if gi != best_g and gg is not None and inter[gi][pi] > 0]
        o = 0.0
        if others:
            in_other = p.intersection(unary_union(others))
            if not in_other.is_empty:
                in_other_not_g = in_other.difference(g)
                o = in_other_not_g.area / p.area if not in_other_not_g.is_empty else 0.0
        s_vals[pi] = _iou(p, g, best) * (1.0 - o)
        assigned[pi] = best_g
    best_for_g: Dict[int, int] = {}
    for pi, gi in enumerate(assigned):
        if gi < 0:
            continue
        if gi not in best_for_g or s_vals[pi] > s_vals[best_for_g[gi]]:
            best_for_g[gi] = pi
    for pi, gi in enumerate(assigned):
        if gi >= 0 and best_for_g[gi] != pi:
            s_vals[pi] = 0.0
    acc.s_sum += sum(s_vals)


def match_image(gts: List[dict], preds: List[dict], cls: str) -> List[Tuple[int, int, float]]:
    """第 6 節配對：回傳 [(該類別內 GT 序, 該類別內預測序, IoU)]。"""
    g_polys = [to_polygon(g["points"]) for g in gts if g["label"] == cls]
    p_polys = [to_polygon(p["points"]) for p in preds if p["label"] == cls]
    cands = []
    valid_p = [(pi, p) for pi, p in enumerate(p_polys) if p is not None]
    tree = STRtree([p for _, p in valid_p]) if valid_p else None
    for gi, g in enumerate(g_polys):
        if g is None or tree is None:
            continue
        for j in tree.query(g, predicate="intersects"):
            pi, p = valid_p[int(j)]
            inter = g.intersection(p).area
            iou = _iou(g, p, inter)
            if iou >= 0.5:
                cands.append((-iou, gi, pi))
    cands.sort()
    used_g, used_p, out = set(), set(), []
    for niou, gi, pi in cands:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        out.append((gi, pi, -niou))
    return out


def is_blank_reason(r) -> bool:
    return not isinstance(r, str) or not r.strip()


@dataclass
class EvalResult:
    f1_tiou: float
    f1_text: float
    score: float
    per_class: Dict[str, Dict[str, float]]
    text_detail: Dict[str, object] = field(default_factory=dict)


def evaluate(gt: Dict[str, List[dict]], pred: Dict[str, List[dict]], keys: Optional[Iterable[str]] = None,
             gt_category: Optional[Callable[[str, dict], Optional[str]]] = None,
             references: Optional[Dict[str, List[str]]] = None,
             text_scorer: Optional[Callable[[List[str], List[List[str]]], List[float]]] = None) -> EvalResult:
    """gt/pred：{影像 key: [ {label, points, reason?} ]}。keys：subset 影像清單（預設 gt 全部 key）。
    gt_category(key, gt_obj) → 成因類別（None 不計）；references：類別 → 參考句；text_scorer(cands, refs) → 每句最高 F1。
    三者皆給才算 F1_TEXT，否則 F1_TEXT = 0。"""
    keys = list(keys) if keys is not None else list(gt.keys())
    acc = {c: ClassAccum() for c in CLASSES}
    for k in keys:
        g_objs = gt.get(k, [])
        p_objs = pred.get(k, [])
        for c in CLASSES:
            localization_image(g_objs, p_objs, c, acc[c])
    per_class = {c: {"F1": acc[c].f1(), "R": acc[c].recall(), "P": acc[c].precision(), "n_gt": acc[c].n_gt, "n_pred": acc[c].n_pred} for c in CLASSES}
    listed = [c for c in CLASSES if acc[c].n_gt + acc[c].n_pred > 0]
    f1_tiou = sum(acc[c].f1() for c in listed) / len(listed) if listed else 0.0
    f1_text, detail = 0.0, {}
    if gt_category is not None and references is not None and text_scorer is not None:
        f1_text, detail = text_score(gt, pred, keys, gt_category, references, text_scorer)
    return EvalResult(f1_tiou, f1_text, 0.7 * f1_tiou + 0.3 * f1_text, per_class, detail)


def text_score(gt, pred, keys, gt_category, references, text_scorer) -> Tuple[float, Dict[str, object]]:
    """第 7 節：回傳 (F1_TEXT, 明細)。"""
    G = set()
    matched: List[Tuple[str, object]] = []
    for k in keys:
        g_objs = gt.get(k, [])
        p_objs = pred.get(k, [])
        for c in ANOMALY:
            g_cls = [g for g in g_objs if g["label"] == c]
            p_cls = [p for p in p_objs if p["label"] == c]
            for g in g_cls:
                cat = gt_category(k, g)
                if cat is not None:
                    G.add(cat)
            for gi, pi, _ in match_image(g_objs, p_objs, c):
                cat = gt_category(k, g_cls[gi])
                if cat is None:
                    continue
                matched.append((cat, p_cls[pi].get("reason")))
    if not G:
        return 0.0, {"G": [], "note": "subset 無異常 GT"}
    per_cat: Dict[str, List[float]] = {c: [] for c in G}
    need = [(i, cat, r) for i, (cat, r) in enumerate(matched) if not is_blank_reason(r)]
    scores = [0.0] * len(matched)
    if need:
        vals = text_scorer([r.strip() for _, _, r in need], [references[cat] for _, cat, _ in need])
        for (i, _, _), v in zip(need, vals):
            scores[i] = float(v) if (isinstance(v, (int, float)) and math.isfinite(v)) else 0.0
    for (cat, _), s in zip(matched, scores):
        per_cat[cat].append(s)
    m = {c: (sum(v) / len(v) if v else None) for c, v in per_cat.items()}
    if any(v is None or v <= 0 for v in m.values()):
        raw = 0.0
    else:
        raw = len(m) / sum(1.0 / v for v in m.values())
    f1_text = min(max((raw - 0.30) / 0.40, 0.0), 1.0)
    return f1_text, {"G": sorted(G), "m": m, "raw": raw, "n_matched": len(matched), "n_matched_per_cat": {c: len(v) for c, v in per_cat.items()}}


class BertScoreScorer:
    """與 kit 相同設定的 BERTScore（bert-base-chinese、第 8 層、zh、rescale、不用 idf）。多參考取最高 F1。有快取。"""

    def __init__(self, device: Optional[str] = None, batch_size: int = 64):
        from bert_score import BERTScorer
        self.scorer = BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh", rescale_with_baseline=True, device=device, batch_size=batch_size)
        self.cache: Dict[Tuple[str, Tuple[str, ...]], float] = {}

    def __call__(self, cands: List[str], refs: List[List[str]]) -> List[float]:
        out: List[Optional[float]] = [None] * len(cands)
        todo = []
        for i, (c, r) in enumerate(zip(cands, refs)):
            key = (c, tuple(r))
            if key in self.cache:
                out[i] = self.cache[key]
            else:
                todo.append(i)
        if todo:
            P, R, F = self.scorer.score([cands[i] for i in todo], [list(refs[i]) for i in todo])
            for j, i in enumerate(todo):
                v = float(F[j].item())
                self.cache[(cands[i], tuple(refs[i]))] = v
                out[i] = v
        return [float(v) for v in out]
