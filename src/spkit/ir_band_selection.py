"""偽彩色熱點補強的互斥測量帶（只用標準函式庫，可直接附在遠端唯讀腳本前執行）。

只在 colored 為 True 的 IR 影像挑模組：CNN 熱點機率落在 [cnn_low, cnn_high)，且（若給 rel_min）relhot ≥ rel_min。
cnn_high 不得超過 v5c 的熱點門檻 0.05，保證只挑原本不是熱點的模組。回傳完整 pdet：選中＝1.0，其餘＝0.0。
"""
import math

BASE_HOTSPOT_THRESHOLD = 0.05


def _probability(value, context):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'invalid probability: {context}')
    return float(value)


def _complete_rows(det, table, context):
    if not isinstance(table, dict) or set(table) != set(det):
        raise ValueError(f'{context} image keys differ from detections')
    output = {}
    for key, objects in det.items():
        entries = table[key]
        if not isinstance(objects, list) or not isinstance(entries, list):
            raise ValueError(f'invalid {context} rows: {key}')
        by_id = {}
        for entry in entries:
            if not isinstance(entry, dict) or type(entry.get('obj')) is not int:
                raise ValueError(f'noninteger {context} obj: {key}')
            if entry['obj'] in by_id:
                raise ValueError(f'duplicate {context} obj: {key}/{entry["obj"]}')
            by_id[entry['obj']] = entry
        if set(by_id) != set(range(len(objects))):
            raise ValueError(f'{context} objects missing: {key}')
        output[key] = [by_id[i] for i in range(len(objects))]
    return output


def _vlm_rows(det, vlm):
    if not isinstance(vlm, dict) or set(vlm) != set(det):
        raise ValueError('VLM image keys differ from detections')
    for key, objects in det.items():
        values = vlm[key]
        if not isinstance(values, list) or len(values) != len(objects):
            raise ValueError(f'VLM scores do not cover objects: {key}')
        for i, v in enumerate(values):
            _probability(v, f'{key}/{i} VLM score')
    return vlm


def anchor_threshold(det, cls, colored, vlm, *, quantile=0.2, cnn_min=BASE_HOTSPOT_THRESHOLD):
    """以偽彩色影像中 CNN 已判為熱點（≥cnn_min）的模組作正樣本代理，取其 VLM 分數的下分位數作門檻。"""
    quantile = _probability(quantile, 'quantile')
    rows = _complete_rows(det, cls, 'classifier'); _vlm_rows(det, vlm)
    values = sorted(vlm[k][i] for k, objs in det.items() if colored[k] for i in range(len(objs))
                    if _probability(rows[k][i]['p_cls'][1], f'{k}/{i}') >= cnn_min)
    if not values:
        raise ValueError('no CNN-confirmed colored hotspots to anchor the threshold')
    return values[min(len(values) - 1, int(quantile * len(values)))]


def select_vlm_band(det, cls, relhot, colored, vlm, *, threshold, cnn_high=0.001, rel_max=0.5, cap=400, min_size=100):
    """偽彩色 ∧ CNN<cnn_high ∧ relhot<rel_max ∧ VLM≥threshold；超過 cap 取分數最高者（同分依影像鍵、物件序），少於 min_size 拒絕。"""
    threshold = _probability(threshold, 'threshold'); cnn_high = _probability(cnn_high, 'cnn_high'); rel_max = _probability(rel_max, 'rel_max')
    if threshold <= 0 or not 0 < cnn_high <= BASE_HOTSPOT_THRESHOLD or rel_max <= 0:
        raise ValueError('invalid VLM band policy')
    if type(cap) is not int or type(min_size) is not int or not 1 <= min_size <= cap:
        raise ValueError('cap and min_size must be integers with 1 <= min_size <= cap')
    if not isinstance(colored, dict) or set(colored) != set(det) or any(type(v) is not bool for v in colored.values()):
        raise ValueError('colored flags must be booleans for exactly the detection images')
    cls_rows = _complete_rows(det, cls, 'classifier'); rel_rows = _complete_rows(det, relhot, 'relhot'); _vlm_rows(det, vlm)
    pool = []
    for key, objects in det.items():
        if not colored[key]:
            continue
        for i in range(len(objects)):
            p = _probability(cls_rows[key][i]['p_cls'][1], f'{key}/{i} hotspot probability')
            q = _probability(rel_rows[key][i].get('p_rel'), f'{key}/{i} relhot')
            if p < cnn_high and q < rel_max:
                pool.append((key, i))
    passing = sorted((k, i) for k, i in pool if vlm[k][i] >= threshold)
    passing.sort(key=lambda ki: -vlm[ki[0]][ki[1]])
    kept = passing[:cap]
    if len(kept) < min_size:
        raise ValueError(f'VLM band too small: {len(kept)} < {min_size}')
    chosen = set(kept)
    pdet = {key: [{'obj': i, 'p_det': 1.0 if (key, i) in chosen else 0.0} for i in range(len(objects))] for key, objects in det.items()}
    return pdet, {'pool': len(pool), 'passing': len(passing), 'kept': len(kept), 'threshold': threshold,
                  'min_kept_score': min(vlm[k][i] for k, i in kept)}


def select_band(det, cls, relhot, colored, *, cnn_low, cnn_high, rel_min=None):
    cnn_low = _probability(cnn_low, 'cnn_low'); cnn_high = _probability(cnn_high, 'cnn_high')
    if not cnn_low < cnn_high <= BASE_HOTSPOT_THRESHOLD:
        raise ValueError('band must satisfy 0 <= cnn_low < cnn_high <= base hotspot threshold')
    if rel_min is not None:
        rel_min = _probability(rel_min, 'rel_min')
    if not isinstance(colored, dict) or set(colored) != set(det) or any(type(v) is not bool for v in colored.values()):
        raise ValueError('colored flags must be booleans for exactly the detection images')
    cls_rows = _complete_rows(det, cls, 'classifier')
    rel_rows = _complete_rows(det, relhot, 'relhot')
    pdet = {}
    for key, objects in det.items():
        rows = []
        for i in range(len(objects)):
            p_cls = cls_rows[key][i].get('p_cls')
            if not isinstance(p_cls, list) or len(p_cls) != 3:
                raise ValueError(f'invalid p_cls: {key}/{i}')
            p = _probability(p_cls[1], f'{key}/{i} hotspot probability')
            q = _probability(rel_rows[key][i].get('p_rel'), f'{key}/{i} relhot')
            hit = colored[key] and cnn_low <= p < cnn_high and (rel_min is None or q >= rel_min)
            rows.append({'obj': i, 'p_det': 1.0 if hit else 0.0})
        pdet[key] = rows
    return pdet


# ---- 11/10 搭配量測：合併互斥帶、取排名區間、用 VLM 把關、互斥檢查 ----

def _binary_rows(pdet, context, shape=None):
    """檢查 {影像鍵: [{'obj': i, 'p_det': 0.0 或 1.0}，依序]}；回傳 {鍵: 物件數}，給 shape 時必須完全一致。"""
    if not isinstance(pdet, dict):
        raise ValueError(f'{context} must be a dict')
    found = {}
    for key, rows in pdet.items():
        if not isinstance(rows, list):
            raise ValueError(f'invalid {context} rows: {key}')
        for i, row in enumerate(rows):
            if not isinstance(row, dict) or type(row.get('obj')) is not int or row['obj'] != i:
                raise ValueError(f'{context} objects out of order: {key}/{i}')
            if type(row.get('p_det')) is not float or row['p_det'] not in (0.0, 1.0):
                raise ValueError(f'{context} p_det must be 0.0 or 1.0: {key}/{i}')
        found[key] = len(rows)
    if shape is not None and found != shape:
        raise ValueError(f'{context} images or object counts differ')
    return found


def _chosen(pdet):
    return {(k, r['obj']) for k, rows in pdet.items() for r in rows if r['p_det'] == 1.0}


def _from_chosen(shape, chosen):
    return {k: [{'obj': i, 'p_det': 1.0 if (k, i) in chosen else 0.0} for i in range(n)] for k, n in shape.items()}


def count_pdet(pdet):
    _binary_rows(pdet, 'pdet')
    return len(_chosen(pdet))


def union_pdet(*pdets):
    """任一帶選中即選中；所有帶的影像與物件必須完全一致。"""
    if not pdets:
        raise ValueError('nothing to combine')
    shape = _binary_rows(pdets[0], 'band 1')
    chosen = set()
    for n, p in enumerate(pdets, 1):
        _binary_rows(p, f'band {n}', shape)
        chosen |= _chosen(p)
    return _from_chosen(shape, chosen)


def difference_pdet(outer, inner):
    """outer 選中、inner 沒選中的部分（例如 VLM 前 800 名減前 400 名＝第 401–800 名）；inner 必須是 outer 的子集。"""
    shape = _binary_rows(outer, 'outer band')
    _binary_rows(inner, 'inner band', shape)
    a, b = _chosen(outer), _chosen(inner)
    if not b <= a:
        raise ValueError('inner band is not contained in the outer band')
    return _from_chosen(shape, a - b)


def gate_pdet(pdet, vlm, threshold):
    """只保留 VLM 也判為熱點（分數 ≥ threshold）的選中模組。"""
    threshold = _probability(threshold, 'threshold')
    if threshold <= 0:
        raise ValueError('gate threshold must be positive')
    shape = _binary_rows(pdet, 'band')
    if not isinstance(vlm, dict) or set(vlm) != set(shape):
        raise ValueError('VLM image keys differ from the band')
    for key, n in shape.items():
        if not isinstance(vlm[key], list) or len(vlm[key]) != n:
            raise ValueError(f'VLM scores do not cover objects: {key}')
        for i, v in enumerate(vlm[key]):
            _probability(v, f'{key}/{i} VLM score')
    return _from_chosen(shape, {(k, i) for k, i in _chosen(pdet) if vlm[k][i] >= threshold})


def assert_disjoint(named):
    """各帶兩兩互不重疊；重疊時錯誤訊息指出是哪兩帶。"""
    if not isinstance(named, dict) or len(named) < 2:
        raise ValueError('need at least two named bands')
    sets, shape = {}, None
    for name, p in named.items():
        found = _binary_rows(p, f'band {name}', shape)
        shape = found if shape is None else shape
        sets[name] = _chosen(p)
    names = list(sets)
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            both = sets[names[x]] & sets[names[y]]
            if both:
                raise ValueError(f'bands {names[x]} and {names[y]} overlap on {len(both)} modules')
