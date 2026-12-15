# 本機（純 Python）：用全部已量批次的實測命中，逐旗標反推「哪個影像特徵能解釋各批命中」（批次比例學習，LLP）。
#   模型：旗標 k 是真熱點的機率 h_k = sigmoid(a + b·z(特徵_k))；每批的預測命中 = 批內平均；以批次大小加權的平方誤差擬合 (a, b)。
#   讀數：留一批誤差（LOO）對只有截距（每個旗標同一個機率）的 LOO；正對照（植入已知規則再擬合）、負對照（特徵在旗標間打亂）。
#   限制（寫在前面）：批次命中是兩套換算的中間值、各批由不同挑選者挑出；這只是「哪個特徵和各批命中一致」的線索，不是逐個標籤。
import json, math, os, pathlib, random, statistics
T = pathlib.Path(os.environ['AICUP_WORK']); D = T / 'v20'; J = D / 'hn_r1'
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))  # noqa: E731
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
F = load(J / 'hot_profile_out.json')['flags']
FEAT = ['p50', 'spread', 'sat', 'tex', 'peak', 'area', 'comp', 'elong', 'x', 'y', 'edge', 'ring', 'dark']


def keyset(fn):
    P = load(D / fn); P = (P.get('relabelled') or P.get('relabeled')) if isinstance(P, dict) else P
    out = set()
    for x in P:
        fr, o = (x.split('|') if isinstance(x, str) else (x[0], x[1])); out.add(f'{stem(fr)}|{int(o)}')
    return out


S = lambda f, k: set(load(J / f)[k])  # noqa: E731
v34d = set(load(J / 'v34d_list.json')); v34i = set(load(J / 'v34i_list.json'))
B = [('v33a_rm70', S('v33a_sets.json', 'remove'), 0.17), ('v34i_60', v34i, 0.29), ('left37', set(load(J / 'v34k_sets.json')['left37']), 0.30),
     ('o103', S('v33b_sets.json', 'remove') - v34d - v34i, 0.355), ('v34d_63', v34d, 0.56), ('v33c_43', S('v33c_sets.json', 'remove'), 0.68),
     ('v36a_80', S('v36a_sets.json', 'low80'), 0.475), ('v36b_60', S('v36bb_sets.json', 'low'), 0.68),
     ('v22a', keyset('v22a_rm_replay150_positions.json'), 0.537), ('v22b', keyset('v22b_rm_unlinked144_positions.json'), 0.502),
     ('v23c', keyset('v23c_positions.json'), 0.49), ('v29a', keyset('v29a_positions.json'), 0.62), ('v29d', keyset('v29d_positions.json'), 0.61),
     ('v31c', keyset('v31c_positions.json'), 0.44)]
B = [(n, [k for k in ks if k in F], h) for n, ks, h in B]
print('批次：', [(n, len(ks), h) for n, ks, h in B])
keys = sorted(set().union(*[set(ks) for _, ks, _ in B]))
print('涉及旗標', len(keys))
sig = lambda t: 1 / (1 + math.exp(-t))  # noqa: E731


def zf(f, ks):
    v = [F[k][f] for k in ks]; m, s = statistics.mean(v), statistics.pstdev(v) or 1.0
    return {k: (F[k][f] - m) / s for k, f_ in zip(ks, [f] * len(ks))}


AG = [i / 5 for i in range(-15, 16)]; BG = [i / 5 for i in range(-15, 16)]
NB = 20


def prep(z, batches):
    zs = sorted(z[k] for k in keys); edges = [zs[int(len(zs) * i / NB)] for i in range(1, NB)]
    def bi(v):
        lo = 0
        for e in edges:
            if v >= e:
                lo += 1
        return lo
    bins = {k: bi(z[k]) for k in keys}
    zc = [0.0] * NB; cnt = [0] * NB
    for k in keys:
        zc[bins[k]] += z[k]; cnt[bins[k]] += 1
    zc = [zc[i] / cnt[i] if cnt[i] else 0.0 for i in range(NB)]
    C = []
    for _, ks, h in batches:
        c = [0] * NB
        for k in ks:
            c[bins[k]] += 1
        C.append((c, len(ks), h))
    return zc, C


def fit_c(zc, C):
    best = None
    for b in BG:
        for a in AG:
            sv = [sig(a + b * v) for v in zc]
            e = 0.0
            for c, n, h in C:
                p = sum(ci * si for ci, si in zip(c, sv)) / n; e += n * (p - h) ** 2
            if best is None or e < best[0]:
                best = (e, a, b)
    return best


def fit(z, batches):
    zc, C = prep(z, batches); return fit_c(zc, C)


def loo(z):
    zc, C = prep(z, B); tot = 0.0
    for j in range(len(C)):
        e, a, b = fit_c(zc, C[:j] + C[j + 1:])
        c, n, h = C[j]; p = sum(ci * sig(a + b * v) for ci, v in zip(c, zc)) / n; tot += n * (p - h) ** 2
    return tot / sum(n for _, n, _ in C)


z0 = {k: 0.0 for k in keys}
loo0 = loo(z0)
print('只有截距的 LOO 均方誤差 %.4f' % loo0)
res = {}
for f in FEAT:
    z = zf(f, keys); e, a, b = fit(z, B); l = loo(z)
    res[f] = (l, b)
    print('%-7s 斜率 b=%+.1f  LOO %.4f（比截距 %+.0f%%）' % (f, b, l, 100 * (l - loo0) / loo0))
# 正對照：植入「peak 決定命中」（b=1.0，截距調到整體約 0.5），照各批成員算出批次命中再加批次大小相稱的雜訊，看能不能抓回來。
rng = random.Random(1129)
zp = zf('peak', keys)
for b0 in (0.5, 1.0):
    hits = []
    for rep in range(3):
        Bp = []
        for n, ks, h in B:
            p = statistics.mean(sig(0.0 + b0 * zp[k]) for k in ks); se = math.sqrt(max(p * (1 - p), 0.05) / len(ks))
            Bp.append((n, ks, min(max(p + rng.gauss(0, se), 0.0), 1.0)))
        Bsave = B[:]; B[:] = Bp
        l0 = loo(z0); lp = loo(zp); e, a, b = fit(zp, B)
        B[:] = Bsave
        hits.append((round(b, 1), round(100 * (lp - l0) / l0)))
    print('正對照 植入 b=%.1f：抓回的斜率與 LOO 改善 %s' % (b0, hits))
# 負對照：最好的那個特徵在旗標間打亂 3 次
bestf = min(res, key=lambda f: res[f][0])
for rep in range(3):
    v = [zf(bestf, keys)[k] for k in keys]; rng.shuffle(v); zs = dict(zip(keys, v))
    print('負對照（%s 打亂）LOO 比截距 %+.0f%%' % (bestf, 100 * (loo(zs) - loo0) / loo0))
