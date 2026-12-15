# 本機：推估實際溫差 dT＝亮斑突出量（灰階）÷ 影格增益 exp(g)，在已實測對照上和「只看突出量」「只看拉伸」比（否證用）。
# 突出量兩種：局部亮度超出量 R（locex）、孤立亮斑 B（isoblob）。g＝11/25 frame_stretch.py 的相對增益（對數）。
import json, math, os, pathlib
T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'
G = json.loads((T / 'v20/frame_gain.json').read_text())
R = json.loads((J / 'locex_out.json').read_text())['flags']; tab = json.loads((J / 'feat_table.json').read_text())
fr = lambda k: k.split('|')[0]  # noqa: E731
L = lambda f, k: set(json.loads((J / f).read_text(encoding='utf-8'))[k])  # noqa: E731
rm70, keep54 = L('v33a_sets.json', 'remove'), L('v33a_sets.json', 'keep')
K = json.loads((J / 'v34k_sets.json').read_text()); i60 = set(json.loads((J / 'v34i_list.json').read_text()))
g226 = L('v33b_sets.json', 'remove'); d63 = set(json.loads((J / 'v34d_list.json').read_text())); o103 = g226 - d63 - i60; g43 = L('v33c_sets.json', 'remove')
feats = {'R': lambda k: R[k][0], 'B': lambda k: tab[k]['B'], '−g（拉伸小）': lambda k: -G[fr(k)],
         'R÷增益': lambda k: R[k][0] / math.exp(G[fr(k)]), 'B÷增益': lambda k: tab[k]['B'] / math.exp(G[fr(k)])}


def auc(a, b):
    n = 0.0
    for x in a:
        for y in b:
            n += 1.0 if x > y else 0.5 if x == y else 0.0
    return n / (len(a) * len(b))


def upper(p1, p2):
    return p1 * (1 - p2) + 0.5 * (p1 * p2 + (1 - p1) * (1 - p2))


pairs = [('54 對 70', keep54, rm70, 0.8, 0.17), ('43 對 70', g43, rm70, 0.68, 0.17), ('26 對 37', set(K['right26']), set(K['left37']), 0.9, 0.30),
         ('103 對 60', o103, i60, 0.35, 0.29), ('43 對 226 裡的 163（非細長）', g43, i60 | o103, 0.68, 0.33)]
print('%-28s %6s' % ('對照（命中高 對 低）', '上限') + ''.join('%12s' % f for f in feats))
for name, hi, lo, p1, p2 in pairs:
    a = [k for k in hi if fr(k) in G]; b = [k for k in lo if fr(k) in G]
    print('%-28s %6.3f' % (name, upper(p1, p2)) + ''.join('%12.3f' % auc([feats[f](k) for k in a], [feats[f](k) for k in b]) for f in feats))
