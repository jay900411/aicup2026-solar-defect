# 本機（純 Python，11/29 晚：從上傳結果反推真熱點和模擬差在哪）：
#   每個段 0 旗標取「最後一次被量到的那批」的實測命中（批次層級，不是逐個標籤）；
#   逐批列各特徵中位數，旁邊放模擬正例／負例各型（v2 成像）與訓練真熱點的中位數；
#   再看：哪些特徵跟著批次命中走（批次層級，會被挑選者混淆——只當線索），v2 的段 0 分數又跟著哪些特徵走（逐旗標，不用標籤）。
import json, os, pathlib, statistics
T = pathlib.Path(os.environ['AICUP_WORK']); D = T / 'v20'; J = D / 'hn_r1'
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))  # noqa: E731
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
src = (J / 'seg0_flags_arm_run_d.py').read_text(encoding='utf-8')
FLAGS = json.loads(src.split('FLAGS = json.loads(r"""')[1].split('""")')[0])
H = load(J / 'hot_profile_out.json'); F = H['flags']
FEAT = ['p50', 'spread', 'sat', 'tex', 'peak', 'area', 'comp', 'elong', 'x', 'y', 'edge', 'ring', 'dark']
cells = load(D / 'cells_20261121.json')
dcell = {f'{stem(f)}|{int(i)}' for f, i in cells['D VLM 並排最不明顯']}
S = lambda f, k: set(load(J / f)[k])  # noqa: E731
v34d = set(load(J / 'v34d_list.json')); v34i = set(load(J / 'v34i_list.json'))
o103 = S('v33b_sets.json', 'remove') - v34d - v34i
K = load(J / 'v34k_sets.json')
batches = [('v33a 拔的 70', S('v33a_sets.json', 'remove'), 0.17), ('v34i 的 60', v34i, 0.29), ('左緣亮帶 37（推）', set(K['left37']), 0.30),
           ('v35c 另外 103', o103, 0.355), ('v36a 的 80', S('v36a_sets.json', 'low80'), 0.475), ('v36b 的 60', S('v36bb_sets.json', 'low'), 0.68),
           ('v33c 的 43', S('v33c_sets.json', 'remove'), 0.68), ('右緣直立 26（推）', set(K['right26']), 0.90), ('D 群（格）', dcell, 0.81)]
used = set().union(*[b[1] for b in batches[:-1]])
rest = {k for k in FLAGS if k not in used and k not in dcell}
batches.append(('其餘沒單獨量', rest, None))
med = lambda xs: statistics.median(xs) if xs else float('nan')  # noqa: E731
fmt = {'p50': '%6.0f', 'spread': '%6.0f', 'sat': '%6.3f', 'tex': '%6.1f', 'peak': '%6.0f', 'area': '%6.0f', 'comp': '%6.2f', 'elong': '%6.2f',
       'x': '%6.2f', 'y': '%6.2f', 'edge': '%6.1f', 'ring': '%6.1f', 'dark': '%6.3f'}
print('%-16s %4s %5s ' % ('批', '個數', '命中') + ' '.join('%6s' % f for f in FEAT))
rows = []
for n, ks, h in batches:
    ks = [k for k in ks if k in F]
    m = {f: med([F[k][f] for k in ks]) for f in FEAT}; rows.append((n, len(ks), h, m))
    print('%-16s %4d %5s ' % (n, len(ks), '%.2f' % h if h is not None else '  -') + ' '.join(fmt[f] % m[f] for f in FEAT))
print('-- 模擬（中位數；v2 成像）與訓練真熱點 --')
for tag, d in list(H['synth'].items()) + list(H['train_hot'].items()):
    if not tag.startswith('v2|'):
        continue
    print('%-16s %4d %5s ' % (tag[3:], d['n'], '') + ' '.join(fmt[f] % d[f][1] for f in FEAT))
print('-- 舊成像（2gsxb，加模糊）同型對照 --')
for tag, d in list(H['synth'].items()) + list(H['train_hot'].items()):
    if tag.startswith('old|'):
        print('%-16s %4d %5s ' % (tag[4:], d['n'], '') + ' '.join(fmt[f] % d[f][1] for f in FEAT))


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


def sp(a, c):
    a, c = rk(a), rk(c); ma, mc = statistics.mean(a), statistics.mean(c)
    return sum((x - ma) * (y - mc) for x, y in zip(a, c)) / (sum((x - ma) ** 2 for x in a) * sum((y - mc) ** 2 for y in c)) ** 0.5


meas = [r for r in rows if r[2] is not None and r[0] != 'D 群（格）']
print('-- 批次層級：特徵中位數 vs 批次命中（%d 批，Spearman；會被挑選者混淆，只當線索）--' % len(meas))
print('   ' + '  '.join('%s %+.2f' % (f, sp([r[3][f] for r in meas], [r[2] for r in meas])) for f in FEAT))
d2 = load(J / 'seg0_flags_v2.json'); R2 = [rk(d2['seeds'][s]) for s in sorted(d2['seeds'])]
v2r = {k: statistics.mean(r[i] for r in R2) for i, k in enumerate(FLAGS)}
ks = [k for k in FLAGS if k in F]
print('-- 逐旗標：v2 段 0 分數名次 vs 特徵（%d 個，Spearman；不用標籤）--' % len(ks))
print('   ' + '  '.join('%s %+.2f' % (f, sp([F[k][f] for k in ks], [v2r[k] for k in ks])) for f in FEAT))
