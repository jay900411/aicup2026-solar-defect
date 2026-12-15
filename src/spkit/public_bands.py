"""由公開熱點分項換算互斥帶的加權命中率（11/08 起的量測方法）。

近似：F1 ≈ 2T／(P＋G)。T＝IoU 加權的命中數，P＝預測數，G＝公開子集等效的 GT 熱點數（11/08 由三份公開分數聯立求得約 1,215，誤差約 ±10%）。
前提：公開子集按比例抽樣、各帶互斥（命中可相加）。只用來在影像類型或分數帶這種粗層級做決策，不逐張修改。
注意（11/15 起存疑，見 docs/ops/experiments.md 11/15）：
- 官方 F1 是 2RP/(R+P)，R、P 分開加總（src/spkit/eval/kit_metric.py）；本近似假設兩者加總相同，數量少的類別（裂縫）不成立。
- 公開子集不是整段航段切、也不是均勻抽樣：段 0 的公開比例偏高（估 0.65，其他航段約 0.40–0.45；docs/ops/experiments.md 11/15 02:30）。
  P 應只數公開影像裡的預測；段 0 批次的 h 估計值約為 k·h −（k−1）·F1/2（k＝段 0 公開比例／平均），只在段 0 內部比較時一致。
"""
import math


def _check(name, value, low=None, high=None, integer=False):
    if integer and type(value) is not int:
        raise ValueError(f'{name} must be an integer')
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    if (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f'{name} out of range: {value}')
    return value


def weighted_hits(pred, score, G):
    """由預測數與 F1 分項反推加權命中 T。"""
    _check('pred', pred, 0); _check('score', score, 0, 1); _check('G', G, 1)
    return score * (pred + G) / 2


def break_even(score):
    """新增集合的命中率要高於這個值，分項才會上升（＝目前分項的一半）。"""
    return _check('score', score, 0, 1) / 2


def added_hit_rate(*, base_pred, base_score, n_added, new_score, G):
    """基準版加入 n_added 個互斥的新預測後，回傳（新增的加權命中數, 命中率）。"""
    _check('n_added', n_added, 1, integer=True)
    hits = weighted_hits(base_pred + n_added, new_score, G) - weighted_hits(base_pred, base_score, G)
    return hits, hits / n_added


def removed_hit_rate(*, base_pred, base_score, n_removed, new_score, G):
    """基準版拿掉 n_removed 個預測後，回傳（被拿掉那批的加權命中數, 命中率）。"""
    _check('n_removed', n_removed, 1, integer=True)
    if n_removed >= base_pred:
        raise ValueError('cannot remove all predictions')
    hits = weighted_hits(base_pred, base_score, G) - weighted_hits(base_pred - n_removed, new_score, G)
    return hits, hits / n_removed


def seg0_corrected_rate(h_est, score, *, seg0_frac, k0=0.65 / 0.45):
    """舊換算（假設公開子集按比例抽樣）得到的批次命中率 h_est，修正段 0 公開比例偏高的偏差。

    段 0 批次的舊估計約為 k·h −（k−1）·F1/2；批次裡段 0 只占 seg0_frac 時，k＝1＋(k0−1)·seg0_frac。
    反解 h＝(h_est＋(k−1)·score/2)／k。score 是換算時用的熱點分項（取量測後那份）。
    k0＝段 0 公開比例／平均比例，預設 0.65／0.45（11/15 02:30 推論，未驗證）。損益平衡（h＝score/2）不受影響。
    """
    _check('score', score, 0, 1); _check('seg0_frac', seg0_frac, 0, 1); _check('k0', k0, 1)
    if not isinstance(h_est, (int, float)) or not math.isfinite(h_est):
        raise ValueError('h_est must be a finite number')
    k = 1 + (k0 - 1) * seg0_frac
    return (h_est + (k - 1) * score / 2) / k


def merged_score(*, base_pred, base_score, bands, G):
    """基準版加入多個互斥帶（每帶給 (數量, 加權命中)）後的預估分項。"""
    hits = weighted_hits(base_pred, base_score, G); pred = base_pred
    for n, h in bands:
        _check('band size', n, 1, integer=True); _check('band hits', h, 0, n)
        pred += n; hits += h
    return 2 * hits / (pred + G)
