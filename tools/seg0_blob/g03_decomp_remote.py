# 經 stdin 送到 5090（只讀）：sq 兩臂在留出 G03 掉分的拆解（同一批留出列，和 ens_baseline_2g2_remote.py 同一套列與名次）。
# 1) 各臂每個種子與三種子集成的 R1（熱點對有亮斑的正常）、R2（熱點對全部正常）、否決 AUC。
# 2) 反事實：把 2f 的熱點名次配 sq 的亮斑正常名次（與反過來），看是哪一邊在動。
# 3) 逐實體：官方熱點實體、亮斑正常實體在各臂的平均名次；列出 sq 臂相對 2f 動最多的。
# 4) 各臂合成資料的組成（訓練清單裡非真實航次的列，依 group／label／cat 計數）。
import collections, csv, json, pathlib, sys, tempfile
import numpy as np
ROOT = pathlib.Path(sys.executable).parents[2]
TMP = pathlib.Path(tempfile.gettempdir())
S1 = json.loads((ROOT / 'code_releases' / 'vlmhn-5bd76ec' / 'v3b_stage1_out.json').read_text(encoding='utf-8'))
spot = {(r[2], int(r[3])) for r in S1['train'] if r[1] == 'normal' and r[5] >= 0}
man = {(r['key'], int(r['obj'])): (r['group'], r['label'], r['frame']) for r in csv.DictReader(open(ROOT / 'data/derived/crops_rect/manifest_IR.csv', encoding='utf-8'))}
ent_hot = json.loads((ROOT / 'runs/research_20261125/hot_entities_gtidx.json').read_text(encoding='utf-8'))
pairs = json.loads((ROOT / 'runs/research_20261114/train_ir_reshoot.json').read_text(encoding='utf-8'))['pairs']
parent = {}


def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x


for p in pairs:
    if p.get('r') is None or p['r'] < 0.8:
        continue
    for i1, i2 in zip(p['i1'], p['i2']):
        a, b = find((p['k1'], int(i1))), find((p['k2'], int(i2)))
        if a != b:
            parent[a] = b


def load(path):
    d = json.loads(pathlib.Path(path).read_text(encoding='utf-8'))
    return {(k, int(e['obj'])): (float(e['lp_cls'][1]) if 'lp_cls' in e else float(np.log(max(e['p_cls'][1], 1e-12))))
            for k, lst in d.items() for e in lst if int(e['obj']) % 2 == 0}


_cache = {}


def load_c(p):
    p = str(p)
    if p not in _cache:
        _cache[p] = load(p)
    return _cache[p]


def rank_of(p, rows):
    s = load_c(p)
    return pct([s[ko] for ko in rows])


def auc(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return None
    allv = np.concatenate([a, b]); _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    cs = np.cumsum(cnt); r = ((cs - cnt + cs - 1) / 2.0)[inv]
    return round(float((r[:len(a)].sum() - len(a) * (len(a) - 1) / 2) / (len(a) * len(b))), 4)


def pct(vals):
    v = np.asarray(vals, float); _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True); cs = np.cumsum(cnt)
    return ((cs - cnt + cs - 1) / 2.0)[inv] / max(len(v) - 1, 1)


ARMS = {a: [TMP / 'aicup_synth' / f'arm2b_{a}' / f'arm2b_G3_s{s}_s61.json' for s in '012'] for a in ('2f', '2gst', '2gsq', '2gsq2')}
base_paths = sorted((ROOT / 'runs/research_20261119/lp').glob('ir_rect_noctx_lofo1_G3_s*_s61.json'))
base = load_c(base_paths[0])
rows = [ko for ko in base if man.get(ko, (None,))[0] == 'G03' and man[ko][1] in ('hotspot', 'solar_panel')]
y = np.array([man[ko][1] == 'hotspot' for ko in rows])
isspot = np.array([(not yy) and ((ko[0], ko[1] // 2) in spot) for ko, yy in zip(rows, y)])
a0 = np.mean([rank_of(p, rows) for p in base_paths], axis=0)
top = np.argsort(-a0, kind='mergesort')[:int(2 * y.sum())]
out = {'n_rows': len(rows), 'n_hot': int(y.sum()), 'n_spot': int(isspot.sum()), 'top2x': {'hot': int(y[top].sum()), 'norm': int((~y[top]).sum())}}
M = {}; per = {}
for arm, paths in ARMS.items():
    ps = [rank_of(p, rows) for p in paths]
    M[arm] = np.mean(ps, axis=0)
    per[arm] = {'seeds': [{'R1': auc(p_[y], p_[isspot]), 'R2': auc(p_[y], p_[~y]), 'veto': auc(p_[top][y[top]], p_[top][~y[top]])} for p_ in ps],
                'ens': {'R1': auc(M[arm][y], M[arm][isspot]), 'R2': auc(M[arm][y], M[arm][~y]), 'veto': auc(M[arm][top][y[top]], M[arm][top][~y[top]])},
                'hot_rank_mean': round(float(M[arm][y].mean()), 4), 'spot_rank_mean': round(float(M[arm][isspot].mean()), 4), 'hot_rank_min5': [round(float(v), 3) for v in np.sort(M[arm][y])[:5]],
                'spot_rank_top5': [round(float(v), 3) for v in np.sort(M[arm][isspot])[-5:]]}
out['arms'] = per
out['counterfactual_R1'] = {f'hot:{h}|spot:{s}': auc(M[h][y], M[s][isspot]) for h in ('2f', '2gsq', '2gsq2') for s in ('2f', '2gsq', '2gsq2')}
out['counterfactual_veto'] = {f'hot:{h}|norm:{s}': auc(M[h][top][y[top]], M[s][top][~y[top]]) for h in ('2f', '2gsq', '2gsq2') for s in ('2f', '2gsq', '2gsq2')}
# 逐實體
he = collections.defaultdict(list); se = collections.defaultdict(list)
for i, (ko, yy) in enumerate(zip(rows, y)):
    fr = man[ko][2]
    if yy:
        he[ent_hot.get(f'{fr}|{ko[1] // 2}', 'u:' + fr)].append(i)
    elif isspot[i]:
        se[str(find((fr, ko[1] // 2)))].append(i)
ent_hot_tab = sorted(([e, len(ix)] + [round(float(M[a][ix].mean()), 3) for a in ('2f', '2gst', '2gsq', '2gsq2')] for e, ix in he.items()), key=lambda r: r[4] - r[2])
ent_spot_tab = sorted(([e[:60], len(ix)] + [round(float(M[a][ix].mean()), 3) for a in ('2f', '2gst', '2gsq', '2gsq2')] for e, ix in se.items()), key=lambda r: -(r[4] - r[2]))
out['hot_entities(名稱,列數,2f,2gst,2gsq,2gsq2；依 2gsq−2f 由小到大)'] = ent_hot_tab
out['spot_entities_top15(依 2gsq−2f 由大到小)'] = ent_spot_tab[:15]
out['n_hot_entities'] = len(he); out['n_spot_entities'] = len(se)
# 否決範圍（臂 0 前 2×熱點數）裡，被標正常而在 sq 臂名次最高的列
nt = [i for i in top if not y[i]]
out['veto_norm_rows_top10_by_2gsq'] = [[rows[i][0][-40:], rows[i][1] // 2, bool(isspot[i])] + [round(float(M[a][i]), 3) for a in ('2f', '2gst', '2gsq', '2gsq2')] for i in sorted(nt, key=lambda i: -M['2gsq'][i])[:10]]
ht = [i for i in top if y[i]]
out['veto_hot_rows_low10_by_2gsq'] = [[rows[i][0][-40:], rows[i][1] // 2] + [round(float(M[a][i]), 3) for a in ('2f', '2gst', '2gsq', '2gsq2')] for i in sorted(ht, key=lambda i: M['2gsq'][i])[:10]]
# 各臂合成資料組成
REAL = {f'G{n:02d}' for n in range(1, 13)}
comp = {}
for a in ('2f', '2gst', '2gsq', '2gsq2'):
    p = TMP / 'aicup_synth' / f'merged{a}_s61' / 'manifest_IR.csv'
    c = collections.Counter()
    if p.exists():
        for r in csv.DictReader(open(p, encoding='utf-8')):
            if r['group'] not in REAL:
                c[(r['group'], r['label'], pathlib.Path(r['key']).parts[0] if '/' in r['key'] or '\\\\' in r['key'] else r['key'][:14])] += 1
    comp[a] = sorted(([g, l, k, n] for (g, l, k), n in c.items()), key=lambda r: -r[3])[:14]
out['synth_composition(group,label,key 開頭,列數)'] = comp
print(json.dumps(out, ensure_ascii=False))
