# 本機：同一片模組（跨影格實體，dup_pairs r_desc ≥0.8）裡，各旗標視角的亮斑強度相對於該片最清楚那張的比例（局部亮度超出量 R 與孤立亮斑 B）。
# 否證：已實測的對照群裡，「相對偏弱的視角」比例和命中有沒有一致的關係；再數現行旗標裡有多少這種視角、落在哪些格。
import collections, json, os, pathlib, statistics
T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'
tab = json.loads((J / 'feat_table.json').read_text()); R = json.loads((J / 'locex_out.json').read_text())['flags']
objs = json.load(open(J / 'seg0_objs.json', encoding='utf-8')); v25flag = {f"{pathlib.Path(o[0]).stem}|{o[1]}" for o in objs if o[4] == 1}
parent = {}


def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x


for p in json.loads((T / 'v17/fp32/seg0_dup_pairs_v2.json').read_text(encoding='utf-8'))['pairs']:
    if p.get('r_desc', 0) < 0.8:
        continue
    for i1, i2 in zip(p['i1'], p['i2']):
        a, b = find(f"{p['k1']}|{int(i1)}"), find(f"{p['k2']}|{int(i2)}")
        if a != b:
            parent[a] = b
ent = {k: find(k) for k in v25flag}
members = collections.defaultdict(list)
for k in v25flag:
    members[ent[k]].append(k)
rel = {}
for e, ks in members.items():
    if len(ks) < 2:
        continue
    mx = max(R[k][0] for k in ks)
    for k in ks:
        rel[k] = R[k][0] / mx if mx > 0 else 1.0
print('v25 段 0 旗標', len(v25flag), '；在「同一片有 ≥2 個旗標視角」的', len(rel), '個（', sum(len(v) >= 2 for v in members.values()), '片）')
L = lambda f, k: set(json.loads((J / f).read_text(encoding='utf-8'))[k])  # noqa: E731
rm70, keep54 = L('v33a_sets.json', 'remove'), L('v33a_sets.json', 'keep')
K = json.loads((J / 'v34k_sets.json').read_text()); i60 = set(json.loads((J / 'v34i_list.json').read_text()))
g226 = L('v33b_sets.json', 'remove'); d63 = set(json.loads((J / 'v34d_list.json').read_text())); o103 = g226 - d63 - i60; g43 = L('v33c_sets.json', 'remove')
print('已實測群：有相對值的比例、相對值 <0.6 的比例（＝比同片最清楚那張弱 40%% 以上）、中位：')
for name, s, h in (('v33a 拔的 70', rm70, 0.17), ('v34i 60', i60, 0.29), ('左緣 37', set(K['left37']), 0.30), ('另外 103', o103, 0.35), ('43 個', g43, 0.68), ('留下 54', keep54, 0.8), ('右緣 26', set(K['right26']), 0.90)):
    ks = [k for k in s if k in rel]
    print('  %-12s 命中 %.2f  有相對值 %d／%d  <0.6 的比例 %.2f  中位 %.2f' % (name, h, len(ks), len(s), sum(rel[k] < 0.6 for k in ks) / max(len(ks), 1), statistics.median(rel[k] for k in ks) if ks else float('nan')))
cur = [k for k, t in tab.items() if t['grp'] != 'rm70']
weak = [k for k in cur if k in rel and rel[k] < 0.6]
print('現行旗標裡相對值 <0.6 的', len(weak), '個；依群', dict(collections.Counter(tab[k]['grp'] for k in weak)), '；方框', sum(tab[k]['framed'] for k in weak))
json.dump({'rel': rel}, open(J / 'entity_rel_vis.json', 'w'))
