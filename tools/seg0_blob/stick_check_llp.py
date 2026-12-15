# 本機（12/01）：驗「36 群留一群」這把尺本身——它看不看得到唯一有上傳實證的打分器 2f？
# 問題：融合沒放 2f／模板殘差；36 群混了「補熱點」與「改正常」，只用 B 贏截距可能只是分得出兩種群；正對照沒放公開個數抖動。
# 做法：
#   (1) 只留成員 ≥90% 落在 v25 段 0 的 1,052 個旗標裡的群（成員也只留旗標內的）；比較 截距／只用 B／B＋2f 名次／B＋模板殘差 rz／B＋2f＋rz
#       的留一群加權 MAE（λ＝1；同 fusion_llp 的群標籤學習；重疊 >10% 的群一起拿掉）。
#   (2) 正對照：同樣的旗標內群，植入「離影像中心距離」規則（係數 1.5、全體平均 0.45），每群公開個數抖動 ×U(0.7,1.3)，
#       實測命中＝公開命中數÷(0.55×n)（模擬換算誤差）；學到的機率對植入機率的等級相關。
# 判讀（寫在執行前；這個檔先提交再跑）：
#   B＋2f 的 MAE ≤ 0.9×只用 B，且贏過 B 的群 ≥55% → 這把尺看得到 2f，接著把 2f、rz 放進融合重跑；
#   否則 → 這把尺連 2f 都看不到：融合、影格效應、溫差三個結論改標「未定」，不再拿它當關卡，卷積網路群標籤訓練不開。
#   正對照等級相關 <0.6 → 在換算雜訊下，這套群連植入的強規則都學不回來，同樣改標「未定」。
import json
import math
import os
import pathlib

import numpy as np

W = pathlib.Path(__file__).resolve().parents[2]
src = (W / 'tools/seg0_blob/fusion_llp.py').read_text(encoding='utf-8')
g = {'__name__': 'fl', '__file__': str(W / 'tools/seg0_blob/fusion_llp.py')}
exec(compile(src[:src.index('ALL = list(range(len(NAMES)))')], 'fusion_llp_prefix', 'exec'), g)
IDX0, bags0, B, quad = g['IDX'], g['bags'], g['B'], g['quad']
J = pathlib.Path(os.environ['AICUP_WORK']) / 'v20/hn_r1'
ft = json.loads((J / 'feat_table.json').read_text())
r2f = json.loads((J / 'arm2f_flag_rank.json').read_text())
F = sorted(ft)  # v25 段 0 的 1,052 個旗標（v5c 編號）
FI = {k: i for i, k in enumerate(F)}
bags = []
for n, mem, h in bags0:
    inside = [k for k in mem if k in FI]
    if len(inside) >= 0.9 * len(mem) and len(inside) >= 20:
        bags.append((n, inside, h))
print('旗標內的群', len(bags), [b[0] for b in bags])


def bbx(k):
    q = quad(k); xs = [x for x, y in q]; ys = [y for x, y in q]
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


cols = {'B': [max(B[k], -16.0) for k in F], '2f': [r2f[k] for k in F], 'rz': [ft[k]['rz'] for k in F],
        'center': [math.hypot((bbx(k)[0] - 320) / 320, (bbx(k)[1] - 256) / 256) for k in F]}
Zc = {c: (np.array(v) - np.mean(v)) / (np.std(v) + 1e-9) for c, v in cols.items()}


def fit(bag_list, names, lam=1.0, yov=None):
    Xa = np.stack([Zc[c] for c in names], 1) if names else np.zeros((len(F), 0))
    w = np.zeros(len(names)); c = 0.0
    Xb = [(Xa[[FI[k] for k in mem]], (yov[n] if yov else h), len(mem)) for n, mem, h in bag_list]
    m1, v1, m2, v2 = np.zeros(len(names)), np.zeros(len(names)), 0.0, 0.0
    N = sum(n for _, _, n in Xb)
    for it in range(1, 1501):
        gw = 2 * lam * w / N; gc = 0.0
        for xb, h, n in Xb:
            p = 1 / (1 + np.exp(-(xb @ w + c))); pb = float(np.clip(p.mean(), 1e-6, 1 - 1e-6))
            gg = (pb - h) / (pb * (1 - pb)) * n / N; dp = p * (1 - p) / len(p)
            gw += gg * (dp @ xb); gc += gg * dp.sum()
        m1 = 0.9 * m1 + 0.1 * gw; v1 = 0.999 * v1 + 0.001 * gw ** 2; m2 = 0.9 * m2 + 0.1 * gc; v2 = 0.999 * v2 + 0.001 * gc ** 2
        if len(names):
            w -= 0.05 * (m1 / (1 - 0.9 ** it)) / (np.sqrt(v1 / (1 - 0.999 ** it)) + 1e-8)
        c -= 0.05 * (m2 / (1 - 0.9 ** it)) / (math.sqrt(v2 / (1 - 0.999 ** it)) + 1e-8)
    return w, c, Xa


def lobo(names, yov=None):
    errs = []
    for i, (n, mem, h) in enumerate(bags):
        S = set(mem)
        tr = [b for j, b in enumerate(bags) if j != i and len(S & set(b[1])) <= 0.1 * len(mem)]
        w, c, Xa = fit(tr, names, 1.0, yov)
        p = float((1 / (1 + np.exp(-(Xa[[FI[k] for k in mem]] @ w + c)))).mean())
        errs.append((n, len(mem), (yov[n] if yov else h), p))
    return sum(abs(t - p) * m for n, m, t, p in errs) / sum(m for n, m, t, p in errs), errs


res = {}
for names in ([], ['B'], ['B', '2f'], ['B', 'rz'], ['B', '2f', 'rz']):
    m, e = lobo(names); res['+'.join(names) or 'intercept'] = (m, e)
    print(f'  {"+".join(names) or "截距":>10s} 留一群 MAE {m:.3f}')
mB, eB = res['B']; m2f, e2f = res['B+2f']
wins = sum(1 for a, b in zip(e2f, eB) if abs(a[2] - a[3]) < abs(b[2] - b[3])) / len(eB)
sees = m2f <= 0.9 * mB and wins >= 0.55
print(f'判讀：B＋2f {m2f:.3f} ≤0.9×只用 B {0.9 * mB:.3f}？ 贏過 B 的群 {wins:.2f}（≥0.55）→', '看得到 2f' if sees else '連 2f 都看不到')
for (n, m, t, p), (_, _, _, pb) in zip(e2f, eB):
    print(f'    {n:>22s} n={m:4d} 實測 {t:.3f}  B＋2f {p:.3f}  只用B {pb:.3f}')
rng = np.random.default_rng(1)
zc = Zc['center']; a = 0.0
for _ in range(80):
    a += (0.45 - float((1 / (1 + np.exp(-(a + 1.5 * zc)))).mean())) * 4
pt = 1 / (1 + np.exp(-(a + 1.5 * zc)))
yov = {}
for n, mem, h in bags:
    npub_true = max(1, int(round(0.55 * len(mem) * rng.uniform(0.7, 1.3))))
    hits = rng.binomial(npub_true, float(pt[[FI[k] for k in mem]].mean()))
    yov[n] = min(1.0, hits / (0.55 * len(mem)))
w, c, Xa = fit(bags, ['B', '2f', 'rz', 'center'], 1.0, yov)
pl = 1 / (1 + np.exp(-(Xa @ w + c)))
rk = lambda v: np.argsort(np.argsort(v))  # noqa: E731
rho = float(np.corrcoef(rk(pl), rk(pt))[0, 1])
print(f'正對照（公開個數抖動 ×0.7～1.3、換算誤差）：學到對植入 等級相關 {rho:.3f}（≥0.6）；係數', {k: round(float(v), 2) for k, v in zip(['B', '2f', 'rz', 'center'], w)})
json.dump({'mae': {k: v[0] for k, v in res.items()}, 'wins_2f': wins, 'sees_2f': bool(sees), 'pc_rho': rho}, open(J / 'stick_check_out.json', 'w'), indent=1)
