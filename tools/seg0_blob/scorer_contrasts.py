# 本機：各打分者（現行 B、臂 1 全航次、2f、2gsxb、臂 1b）在五組已實測對照上的 AUC（命中高那組對低那組；>0.5 表示打分者把命中高的排得較像熱點）。
# 臂 1 與臂 1b 用三個種子的旗標內名次平均。臂 1b 的分數檔不在時跳過。
import json, os, pathlib, re, statistics
T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'
tab = json.loads((J / 'feat_table.json').read_text())
B = json.loads((T / 'v17/fp32/test_B_fp32.json').read_text())
src = (J / 'arm1all_seg0_remote.py').read_text(encoding='utf-8')
FL1 = json.loads(re.search(r'FLAGS = json\.loads\(r"""(.*?)"""\)', src, re.S).group(1))
A1 = json.loads((J / 'arm1all_seg0.json').read_text())


def rk(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v)
    for j, i in enumerate(o):
        r[i] = j / (len(v) - 1)
    return r


a1 = {k: statistics.mean(x) for k, x in zip(FL1, zip(*[rk(A1[s]) for s in A1]))}
sc = {'現行 B': {k: B[k.split('|')[0]][k.split('|')[1]] for k in tab}, '臂 1（模擬沒糊）': a1, '2f': {k: tab[k]['rk2f'] for k in tab},
      '2gsxb': json.loads((J / 'arm2gsxb_flag_rank.json').read_text())}
p1b = J / 'seg0_flags_1b.json'
if p1b.exists():
    d = json.loads(p1b.read_text()); objs = json.load(open(J / 'seg0_objs.json', encoding='utf-8'))
    flags = [f"{pathlib.Path(o[0]).stem}|{o[1]}" for o in objs if o[4] == 1]
    R = [rk(d['seeds'][s]) for s in d['seeds']]
    sc['臂 1b（模擬加模糊）'] = {k: statistics.mean(r[i] for r in R) for i, k in enumerate(flags)}
    print('臂 1b 沒旗標模組：', d['unflagged_q'])
L = lambda f, k: set(json.loads((J / f).read_text(encoding='utf-8'))[k])  # noqa: E731
rm70, keep54 = L('v33a_sets.json', 'remove'), L('v33a_sets.json', 'keep')
K = json.loads((J / 'v34k_sets.json').read_text()); i60 = set(json.loads((J / 'v34i_list.json').read_text()))
g226 = L('v33b_sets.json', 'remove'); d63 = set(json.loads((J / 'v34d_list.json').read_text())); o103 = g226 - d63 - i60; g43 = L('v33c_sets.json', 'remove')


def auc(a, b):
    n = 0.0
    for x in a:
        for y in b:
            n += 1.0 if x > y else 0.5 if x == y else 0.0
    return n / (len(a) * len(b))


def upper(p1, p2):
    return p1 * (1 - p2) + 0.5 * (p1 * p2 + (1 - p1) * (1 - p2))


pairs = [('54 對 70', keep54, rm70, 0.8, 0.17), ('43 對 70', g43, rm70, 0.68, 0.17), ('26 對 37', set(K['right26']), set(K['left37']), 0.9, 0.30),
         ('103 對 60', o103, i60, 0.35, 0.29), ('43 對 163', g43, i60 | o103, 0.68, 0.33)]
print('%-12s %6s' % ('對照', '上限') + ''.join('%14s' % n for n in sc))
for name, hi, lo, p1, p2 in pairs:
    print('%-12s %6.3f' % (name, upper(p1, p2)) + ''.join('%14.3f' % auc([s[k] for k in hi], [s[k] for k in lo]) for s in sc.values()))
