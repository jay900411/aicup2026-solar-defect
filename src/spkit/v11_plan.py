"""11/10 三份量測 → 下一版（v11）的組合決策與組裝。規則在 11/10 結果出來前登記（docs/ops/submissions.md「2026-11-11 下一版的產製規則」）。

熱點：用公開熱點分項解出各帶的加權命中（spkit.public_bands，F1≈2T／(P＋G)，G 固定），在事先列好的組合裡選預測熱點分項最高的。
- 互斥的帶：v9a 137、v9b 272、v9d 400 個，三帶都在 v10 裡；vlm2 400 個，只在第 2 份。
  dis 128 個是第 3 份拿掉的，包含在 v9a∪v9b 裡（v9a 38 個、v9b 90 個）。
- 直接量到：T(v10)、T(第 2 份)、T(第 3 份)。已知：v5c 的 T0，以及 11/09 量到的 v9b、v9d 分項（在函式內依 G 換算成命中數）。
- 能精確算的組合：v10、v10−v9a、v10−dis、v10＋vlm2、v10＋vlm2−dis、v10−v9a＋vlm2。
- 需要假設的組合：v10−v9a−dis，以及再加 vlm2。dis 的命中在 v9a、v9b 兩部分各占多少不知道，
  所以用可能範圍的下界來比；下界仍贏過最佳的精確組合才選。
裂縫：不加、A、B、C 四選一，取裂縫分項最高的；同分取較小的集合。
紅線（停下分析，不產製）：任一份 F1_TEXT 不是 1.0（TextDropped）；分項和總分對不上；解出的命中不合理。
組裝：只用集合運算，把指定位置的物件換成來源檔同一位置的物件。框不能動，也不能多出模組；IR 成因句照抄來源檔，不重新產生。
"""
import math

from .public_bands import weighted_hits

FILES = ('v10_crackA', 'v10_vlm2_crackB', 'v10_vlm_gate_cnn_crackC')
FIELDS = ('total', 'f1_tiou', 'f1_text', 'hotspot', 'normal', 'crack')
SIZES = {'v9a': 137, 'v9b': 272, 'v9d': 400, 'vlm2': 400, 'dis': 128, 'dis_v9a': 38, 'dis_v9b': 90}
CRACK_ORDER = ('none', 'A', 'B', 'C')


class TextDropped(ValueError):
    """F1_TEXT 掉到 1.0 以下：成因句出了問題，要先分析再決定。"""


def check_results(results, tol=1e-4):
    """三份的七個數字都要在、彼此一致；F1_TEXT 不是 1.0 就丟 TextDropped。"""
    for name in FILES:
        if name not in results:
            raise ValueError(f'missing result for {name}')
        r = results[name]
        for f in FIELDS:
            v = r.get(f)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1:
                raise ValueError(f'{name}.{f} must be a number in [0, 1]')
        if abs(r['f1_tiou'] - (r['hotspot'] + r['normal'] + r['crack']) / 3) > tol:
            raise ValueError(f'{name}: F1_TIoU is not the mean of the three class scores')
        if abs(r['total'] - (0.7 * r['f1_tiou'] + 0.3 * r['f1_text'])) > tol:
            raise ValueError(f'{name}: total is not 0.7*F1_TIoU + 0.3*F1_TEXT')
    dropped = [n for n in FILES if results[n]['f1_text'] < 1.0]
    if dropped:
        raise TextDropped(f'F1_TEXT below 1.0 in {dropped}')


def solve_bands(results, *, G, base_pred, base_score, v9b_score, v9d_score, slack=0.05):
    """解出 v9a、vlm2、dis 三個集合的加權命中，以及 v10 的 T、P。"""
    T = lambda pred, score: weighted_hits(pred, score, G)
    t0 = T(base_pred, base_score)
    v9b_hits = T(base_pred + SIZES['v9b'], v9b_score) - t0
    v9d_hits = T(base_pred + SIZES['v9d'], v9d_score) - t0
    p10 = base_pred + SIZES['v9a'] + SIZES['v9b'] + SIZES['v9d']
    t10 = T(p10, results[FILES[0]]['hotspot'])
    out = {'G': G, 'P10': p10, 'T10': t10, 'T0': t0, 'v9b': v9b_hits, 'v9d': v9d_hits,
           'v9a': t10 - t0 - v9b_hits - v9d_hits,
           'vlm2': T(p10 + SIZES['vlm2'], results[FILES[1]]['hotspot']) - t10,
           'dis': t10 - T(p10 - SIZES['dis'], results[FILES[2]]['hotspot'])}
    for band in ('v9a', 'vlm2', 'dis'):
        n = SIZES[band]
        if not -slack * n <= out[band] <= (1 + slack) * n:
            raise ValueError(f'solved hits for {band} ({out[band]:.1f}) are impossible for {n} predictions')
    return out


def _option(name, ops, pred, hits, G, approx=False, low=None, high=None):
    score = 2 * hits / (pred + G)
    return {'name': name, 'ops': ops, 'pred': pred, 'hits': hits, 'score': score, 'approx': approx,
            'score_low': score if low is None else low, 'score_high': score if high is None else high}


def hotspot_menu(s, *, G):
    """事先列好的熱點組合與預測分項。ops 是對 v10 的操作：-v9a、-dis、+vlm2。"""
    p10, t10, a, v, d = s['P10'], s['T10'], s['v9a'], s['vlm2'], s['dis']
    n = SIZES
    menu = [_option(name, ops, p10 + dp, t10 + dt, G) for name, ops, dp, dt in (
        ('v10', (), 0, 0.0),
        ('v10-v9a', ('-v9a',), -n['v9a'], -a),
        ('v10-dis', ('-dis',), -n['dis'], -d),
        ('v10+vlm2', ('+vlm2',), n['vlm2'], v),
        ('v10+vlm2-dis', ('+vlm2', '-dis'), n['vlm2'] - n['dis'], v - d),
        ('v10-v9a+vlm2', ('-v9a', '+vlm2'), n['vlm2'] - n['v9a'], v - a))]
    # dis 在 v9b 那部分的命中 hb：0 ≤ hb ≤ 90，而且 v9a 那部分（d − hb）不超過 38
    hb_hi = max(0.0, min(float(n['dis_v9b']), d))
    hb_lo = min(max(0.0, d - n['dis_v9a']), hb_hi)
    hb_mid = min(max(d * n['dis_v9b'] / n['dis'], hb_lo), hb_hi)  # 均勻假設，只供參考
    for name, ops, dp, dt in (('v10-v9a-dis', ('-v9a', '-dis'), -n['v9a'] - n['dis_v9b'], -a),
                              ('v10-v9a-dis+vlm2', ('-v9a', '-dis', '+vlm2'), -n['v9a'] - n['dis_v9b'] + n['vlm2'], v - a)):
        pred = p10 + dp
        menu.append(_option(name, ops, pred, t10 + dt - hb_mid, G, approx=True,
                            low=2 * (t10 + dt - hb_hi) / (pred + G), high=2 * (t10 + dt - hb_lo) / (pred + G)))
    return menu


def choose_hotspot(menu):
    """精確組合取預測分項最高（同分時取前面、改動較少的）；需要假設的組合，下界也要贏過它才選。"""
    best = max((o for o in menu if not o['approx']), key=lambda o: o['score'])
    winners = [o for o in menu if o['approx'] and o['score_low'] > best['score']]
    return max(winners, key=lambda o: o['score_low']) if winners else best


def sensitivity(results, known, factors=(0.9, 1.0, 1.1)):
    """G 上下調整時（所有帶都用新的 G 重算），選擇會不會改變。"""
    rows = []
    for f in factors:
        k = dict(known, G=known['G'] * f)
        try:
            choice = choose_hotspot(hotspot_menu(solve_bands(results, **k), G=k['G']))
        except ValueError as e:  # 這個 G 下解出的命中不合理：標出來，不中斷
            rows.append({'G': k['G'], 'choice': 'unsolvable', 'score': None, 'error': str(e)})
            continue
        rows.append({'G': k['G'], 'choice': choice['name'], 'score': choice['score']})
    return rows


def choose_crack(results, *, base):
    """不加／A／B／C 取裂縫分項最高的；同分時 max 取第一個，也就是較小的集合。"""
    values = dict(zip(CRACK_ORDER, (base,) + tuple(results[f]['crack'] for f in FILES)))
    return max(CRACK_ORDER, key=lambda c: values[c]), values


def diff_positions(a, b):
    """兩份提交逐物件比較，回傳不同的 (影像, 編號)。影像或模組數不同就丟錯。"""
    if set(a) != set(b):
        raise ValueError('image keys differ')
    out = set()
    for k in a:
        if len(a[k]) != len(b[k]):
            raise ValueError(f'object count differs in {k}')
        out.update((k, i) for i, (x, y) in enumerate(zip(a[k], b[k])) if x != y)
    return out


def compose(base, overrides):
    """把 overrides {(影像, 編號): 物件} 換進 base 的複本。位置要存在，框不能動。"""
    new = {k: list(v) for k, v in base.items()}
    for (k, i), obj in overrides.items():
        if k not in new or not 0 <= i < len(new[k]):
            raise ValueError(f'no module {k}:{i} in the base')
        if obj.get('points') != new[k][i].get('points'):
            raise ValueError(f'{k}:{i}: the box would move')
        new[k][i] = obj
    return new
