"""按實體平分異常樣本的取樣權重（純 Python）。

訓練集的熱點觀測約 8 成來自約 5 片實體模組（同一片被拍 155 次）。WeightedRandomSampler 若每列都給 anomaly_weight，
那片模組等於佔了 155 倍權重。這裡只在「有實體編號」的異常列之間平分：每個實體的總取樣權重相同，這些列的總權重維持
anomaly_weight×列數。沒有編號的異常列（例如外部資料的單張切片）維持 anomaly_weight，不參與平分，
避免比賽自己的少數實體被大量外部單張稀釋。正常列一律 1.0。
"""
from collections import Counter


def match_by_centroid(rows_xy, gt_xy, max_dist):
    """把切片列（質心）對回同一張影格裡最近的 GT 模組質心；距離超過 max_dist 回 None。
    切片清單的 obj 編號不一定等於 GT 的物件編號（crops_rect 每個模組有兩列），所以用幾何位置對，不靠編號。"""
    out = []
    for x, y in rows_xy:
        best, bj = None, None
        for j, (gx, gy) in enumerate(gt_xy):
            d = ((x - gx) ** 2 + (y - gy) ** 2) ** 0.5
            if best is None or d < best:
                best, bj = d, j
        out.append(bj if best is not None and best <= max_dist else None)
    return out


def balanced_sampler_weights(labels, entity_ids, anomaly_weight):
    if len(labels) != len(entity_ids):
        raise ValueError('labels and entity_ids must have the same length')
    if not (isinstance(anomaly_weight, (int, float)) and anomaly_weight > 0):
        raise ValueError('anomaly_weight must be positive')
    w = [1.0 if y == 0 else float(anomaly_weight) for y in labels]
    mapped = [i for i, y in enumerate(labels) if y != 0 and entity_ids[i] is not None]
    if not mapped:
        return w
    size = Counter(entity_ids[i] for i in mapped)
    per_entity = anomaly_weight * len(mapped) / len(size)
    for i in mapped:
        w[i] = per_entity / size[entity_ids[i]]
    return w


def hardneg_sampler_weights(sampler_w, labels, keys, hard_keys, factor):
    """困難負例加權（2026-11-25）：正常列（label 0）中、鍵在 hard_keys 裡的，取樣權重乘 factor；
    再把所有正常列一起縮放，讓正常列的總權重維持原值（熱點與正常的整體比例不變，只在正常列之間重新分配）。
    異常列不動；hard_keys 裡的異常列不算數。回傳 (新權重 list, 命中的正常列數)。"""
    if not (len(sampler_w) == len(labels) == len(keys)):
        raise ValueError('sampler_w, labels and keys must have the same length')
    if not (isinstance(factor, (int, float)) and factor > 0):
        raise ValueError('factor must be positive')
    w = [float(x) for x in sampler_w]
    hit = [i for i, (y, k) in enumerate(zip(labels, keys)) if y == 0 and k in hard_keys]
    if not hit or factor == 1.0:
        return w, len(hit)
    normal = [i for i, y in enumerate(labels) if y == 0]
    total = sum(w[i] for i in normal)
    for i in hit:
        w[i] *= factor
    new_total = sum(w[i] for i in normal)
    if new_total > 0:
        s = total / new_total
        for i in normal:
            w[i] *= s
    return w, len(hit)
