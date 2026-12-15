# 本機：段 0 五組已實測對照的 AUC（命中高那組對低那組；>0.5＝打分者把命中高的排得較像熱點），加上臂 4x（三種子旗標內名次平均，同分用平均名次）。
# 其他打分者照 scorer_contrasts_2r4.py。只能拿來擋（03:56 登記）：上限欄是完美預測器在那一對的 AUC 上限，超過上限量到的是和挑選者一不一致。
import json, os, pathlib, re, statistics
T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'
tab = json.loads((J / 'feat_table.json').read_text())
B = json.loads((T / 'v17/fp32/test_B_fp32.json').read_text())
objs = json.load(open(J / 'seg0_objs.json', encoding='utf-8'))
flags = [f"{pathlib.Path(o[0]).stem}|{o[1]}" for o in objs if o[4] == 1]


def rk(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for t in range(i, j + 1):
            r[o[t]] = ((i + j) / 2.0) / (len(v) - 1)
        i = j + 1
    return r


def seeds_rank(path):
    d = json.loads(path.read_text())
    R = [rk(d['seeds'][s]) for s in sorted(d['seeds'])]
    return {k: statistics.mean(r[i] for r in R) for i, k in enumerate(flags)}, d.get('unflagged_q')


sc = {'現行 B': {k: B[k.split('|')[0]][k.split('|')[1]] for k in tab}, '2f': {k: tab[k]['rk2f'] for k in tab},
      '2gsxb': json.loads((J / 'arm2gsxb_flag_rank.json').read_text())}
for name, fn in (('2r4', 'seg0_flags_2r4.json'), ('4x', 'seg0_flags_4x.json'), ('v2', 'seg0_flags_v2.json'), ('v3', 'seg0_flags_v3.json')):
    if (J / fn).exists():
        sc[name], uq = seeds_rank(J / fn)
        print(name, '沒旗標模組：', uq)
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


_cells = json.loads((J.parent / 'cells_20261121.json').read_text(encoding='utf-8'))
DC = {f'{pathlib.Path(f).stem}|{int(i)}' for f, i in _cells['D VLM 並排最不明顯']}
pairs = [('54 對 70', keep54, rm70, 0.8, 0.17), ('43 對 70', g43, rm70, 0.68, 0.17), ('26 對 37', set(K['right26']), set(K['left37']), 0.9, 0.30),
         ('103 對 60', o103, i60, 0.35, 0.29), ('43 對 163', g43, i60 | o103, 0.68, 0.33), ('D 對 163（倒轉警報）', DC, i60 | o103, 0.81, 0.33)]
print('%-12s %6s' % ('對照', '上限') + ''.join('%12s' % n for n in sc))
res = {}
for name, hi, lo, p1, p2 in pairs:
    row = {n: round(auc([s[k] for k in hi], [s[k] for k in lo]), 3) for n, s in sc.items()}
    res[name] = {'upper': round(upper(p1, p2), 3), **row}
    print('%-12s %6.3f' % (name, upper(p1, p2)) + ''.join('%12.3f' % v for v in row.values()))
(J / 'scorer_contrasts_v3_out.json').write_text(json.dumps(res, ensure_ascii=False), encoding='utf-8')
