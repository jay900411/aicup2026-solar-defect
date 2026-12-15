# 本機（純 Python，11/29 晚檢查第 1 點）：新成像有沒有改變模型在段 0 的判斷——
#   1052 個段 0 旗標上，逐種子名次相關（Spearman）：同一臂種子之間 vs v2 和 2gsxb 種子之間（4x 對照）。
#   跨臂相關若和臂內差不多，新成像沒有改變分類器在段 0 用的東西。
#   另外：v2 在整個池子 192 個裡最低的 80 個，落在 v36a 的 80 個、v36b 的 60 個、和沒量過的 52 個各幾個。
import itertools, json, os, pathlib, statistics
T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'
src = (J / 'seg0_flags_arm_run_d.py').read_text(encoding='utf-8')
FLAGS = json.loads(src.split('FLAGS = json.loads(r"""')[1].split('""")')[0])


def rk(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for t in range(i, j + 1):
            r[o[t]] = (i + j) / 2.0
        i = j + 1
    return r


def corr(a, c):
    ma, mc = statistics.mean(a), statistics.mean(c)
    return sum((x - ma) * (y - mc) for x, y in zip(a, c)) / (sum((x - ma) ** 2 for x in a) * sum((y - mc) ** 2 for y in c)) ** 0.5


R = {}
for arm, fn in (('v2', 'seg0_flags_v2.json'), ('2gsxb', 'seg0_flags_2gsxb.json'), ('4x', 'seg0_flags_4x.json')):
    d = json.loads((J / fn).read_text())
    R[arm] = [rk(d['seeds'][s]) for s in sorted(d['seeds'])]
out = {}
for arm in R:
    out[f'{arm} 臂內'] = [round(corr(a, b), 3) for a, b in itertools.combinations(R[arm], 2)]
for a1, a2 in (('v2', '2gsxb'), ('4x', '2gsxb'), ('v2', '4x')):
    out[f'{a1} 對 {a2}'] = [round(corr(a, b), 3) for a in R[a1] for b in R[a2]]
for k, v in out.items():
    print('%-14s 平均 %.3f  %s' % (k, statistics.mean(v), v))
mean_rank = {k: statistics.mean(r[i] for r in R['v2']) for i, k in enumerate(FLAGS)}
pool = json.loads((J / 'pool_v36a.json').read_text(encoding='utf-8'))['pool']
a80 = set(json.loads((J / 'v36a_sets.json').read_text(encoding='utf-8'))['low80'])
b60 = set(json.loads((J / 'v36bb_sets.json').read_text(encoding='utf-8'))['low'])
low80 = sorted(pool, key=lambda k: mean_rank[k])[:80]
print('v2 在整個池子最低的 80 個：落在 v36a 的 80 個', len(set(low80) & a80), '、v36b 的 60 個', len(set(low80) & b60), '、沒量過的 52 個', len(set(low80) - a80 - b60))
