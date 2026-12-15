# 本機（12/01）：「溫差假說」檢驗——段 0 標註者看的是溫差（°C），偽彩色每張影像的色階自動拉伸，同樣的色階對比在不同影像代表不同溫差。
# 每張影格的色階寬窄用「該影格各模組平均亮度的四分位距（IQR）」當代理（模組實際溫度差不多 → IQR 大＝色階窄＝每階 °C 少）。
# 估計溫差＝模組內對比（intra_max）÷ 影格 IQR；另加 rel_p95÷IQR、模組在影格裡的相對亮度（(平均−影格中位數)÷IQR）、影格 IQR 本身。
# 同 36 群、同一套群標籤學習與留一群（重疊 >10% 的群一起拿掉）。
# 判讀（寫在執行前；這個檔先提交再跑）：「B＋溫差特徵」λ＝1 的留一群加權 MAE ≤ 0.8×只用 B → 溫差假說有訊號，接著設計量測；否則不成立。
import json
import math
import os
import pathlib
import statistics

import numpy as np

W = pathlib.Path(__file__).resolve().parents[2]
src = (W / 'tools/seg0_blob/fusion_llp.py').read_text(encoding='utf-8')
g = {'__name__': 'fl', '__file__': str(W / 'tools/seg0_blob/fusion_llp.py')}
exec(compile(src[:src.index('ALL = list(range(len(NAMES)))')], 'fusion_llp_prefix', 'exec'), g)
KEYS, IDX, bags, B, M = g['KEYS'], g['IDX'], g['bags'], g['B'], g['M']
J = pathlib.Path(os.environ['AICUP_WORK']) / 'v20/hn_r1'
S = json.loads((J / 'seg0_crop_stats.json').read_text())
byf = {}
for k in KEYS:
    byf.setdefault(k.split('|')[0], []).append(S[k][0])
fstat = {}
for f, v in byf.items():
    q = np.percentile(v, [25, 50, 75])
    fstat[f] = (float(q[1]), max(float(q[2] - q[0]), 1.0))


def row(k):
    med, iqr = fstat[k.split('|')[0]]
    return [max(B[k], -16.0), M[k][0] / iqr, M[k][1] / iqr, (S[k][0] - med) / iqr, iqr]


NAMES = ['B_logp', 'dT_intra', 'dT_rel95', 'mod_pos', 'frame_iqr']
X = np.array([row(k) for k in KEYS], float)
Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
print('影格 IQR 分位（p10/p50/p90）：', [round(float(x), 1) for x in np.percentile([v[1] for v in fstat.values()], [10, 50, 90])])


def fit(bag_list, cols, lam):
    w = np.zeros(len(cols)); c = 0.0
    Xb = [(Z[[IDX[k] for k in mem]][:, cols], h, len(mem)) for n, mem, h in bag_list]
    m1, v1, m2, v2 = np.zeros(len(cols)), np.zeros(len(cols)), 0.0, 0.0
    N = sum(n for _, _, n in Xb)
    for it in range(1, 1501):
        gw = 2 * lam * w / N; gc = 0.0
        for xb, h, n in Xb:
            p = 1 / (1 + np.exp(-(xb @ w + c))); pb = float(np.clip(p.mean(), 1e-6, 1 - 1e-6))
            gg = (pb - h) / (pb * (1 - pb)) * n / N
            dp = p * (1 - p) / len(p)
            gw += gg * (dp @ xb); gc += gg * dp.sum()
        m1 = 0.9 * m1 + 0.1 * gw; v1 = 0.999 * v1 + 0.001 * gw ** 2; m2 = 0.9 * m2 + 0.1 * gc; v2 = 0.999 * v2 + 0.001 * gc ** 2
        w -= 0.05 * (m1 / (1 - 0.9 ** it)) / (np.sqrt(v1 / (1 - 0.999 ** it)) + 1e-8)
        c -= 0.05 * (m2 / (1 - 0.9 ** it)) / (math.sqrt(v2 / (1 - 0.999 ** it)) + 1e-8)
    return w, c


def lobo(cols, lam=1.0):
    errs = []
    for i, (n, mem, h) in enumerate(bags):
        Sm = set(mem)
        tr = [b for j, b in enumerate(bags) if j != i and len(Sm & set(b[1])) <= 0.1 * len(mem)]
        w, c = fit(tr, cols, lam)
        p = float((1 / (1 + np.exp(-(Z[[IDX[k] for k in mem]][:, cols] @ w + c)))).mean())
        errs.append((n, len(mem), h, p))
    return sum(abs(t - p) * m for n, m, t, p in errs) / sum(m for n, m, t, p in errs), errs


mB, eB = lobo([0])
mDT, eDT = lobo([0, 1, 2, 3, 4])
mD, _ = lobo([1, 2, 3, 4])
wins = sum(1 for a, b in zip(eDT, eB) if abs(a[2] - a[3]) < abs(b[2] - b[3])) / len(eB)
print(f'留一群 MAE：只用 B {mB:.3f}｜B＋溫差特徵 {mDT:.3f}｜只用溫差特徵 {mD:.3f}｜贏過 B 的群比例 {wins:.2f}')
print('判讀：B＋溫差', round(mDT, 3), '≤ 0.8×只用 B', round(0.8 * mB, 3), '？→', '溫差假說有訊號' if mDT <= 0.8 * mB else '不成立')
w, c = fit(bags, [0, 1, 2, 3, 4], 1.0)
print('全資料係數：', {NAMES[i]: round(float(w[i]), 2) for i in range(5)})
json.dump({'mae_B': mB, 'mae_B_dT': mDT, 'mae_dT': mD, 'wins': wins}, open(J / 'dt_hypothesis_out.json', 'w'), indent=1)
