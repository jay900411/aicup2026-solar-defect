# 經 stdin 送到 5090（只讀；11/29 往上加量的讀數）：臂 4x（種子 0–5，arm2b_4x）對 2gsxb（種子 0–2 在 arm2b_2gsxb、3–5 在 arm2b_2gsxbc）的
# 逐種子留出讀數（G03／G02／G04：R1、R2、實體 R1、否決 AUC；s61b 切片），指標定義與 holdout_perseed_remote.py 相同。
# 依 03:56 登記判讀：每格 4x 六個種子在 12 個值裡的名次和 W（同分用平均名次），精確單邊 p 用 924 種分法列舉；
# 主讀數 G04 R1、G03 R1：W≥52 判贏；守門 G02 R1、G02 否決、兩個主讀數反方向：W≤26 判輸。
import csv, itertools, json, pathlib, sys, collections
import numpy as np
ROOT = pathlib.Path(sys.executable).parents[2]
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


def ens(paths, rows):
    out = []
    for p in paths:
        s = load(p); out.append(pct([s[ko] for ko in rows]))
    return np.mean(out, axis=0)


def midranks(v):
    v = np.asarray(v, float); order = np.argsort(v, kind='mergesort'); r = np.empty(len(v)); i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1; i = j + 1
    return r


def ranksum(x, y):  # x＝4x、y＝2gsxb；回傳 W 與精確單邊 p（大、小兩個方向）
    if len(x) != 6 or len(y) != 6 or any(v is None for v in x + y):
        return None
    r = midranks(list(x) + list(y)); W = float(r[:6].sum())
    ws = [float(r[list(c)].sum()) for c in itertools.combinations(range(12), 6)]
    return {'W': W, 'p_hi': round(sum(w >= W - 1e-9 for w in ws) / len(ws), 4), 'p_lo': round(sum(w <= W + 1e-9 for w in ws) / len(ws), 4)}


SK = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
ARMS = {'4x': [lambda f, s=s: SK / 'arm2b_4x' / f'arm2b_G{f}_s{s}_s61b.json' for s in range(6)],
        '2gsxb': [lambda f, s=s: SK / 'arm2b_2gsxb' / f'arm2b_G{f}_s{s}_s61b.json' for s in range(3)] +
                 [lambda f, s=s: SK / 'arm2b_2gsxbc' / f'arm2b_G{f}_s{s}_s61b.json' for s in range(3, 6)]}
out = {'perseed': collections.defaultdict(dict), 'tests': {}}
for f in ('4', '3', '2'):
    fl = 'G0' + f
    base_paths = sorted((ROOT / 'runs/research_20261119/lp').glob(f'ir_rect_noctx_lofo1_G{f}_s*_s61.json'))
    base = load(base_paths[0])
    rows = [ko for ko in base if man.get(ko, (None,))[0] == fl and man[ko][1] in ('hotspot', 'solar_panel')]
    y = np.array([man[ko][1] == 'hotspot' for ko in rows])
    isspot = np.array([(not yy) and ((ko[0], ko[1] // 2) in spot) for ko, yy in zip(rows, y)])
    a0 = ens(base_paths, rows)
    top = np.argsort(-a0, kind='mergesort')[:int(2 * y.sum())]

    def metrics(m):
        he, se = collections.defaultdict(list), collections.defaultdict(list)
        for i, (ko, yy) in enumerate(zip(rows, y)):
            fr = man[ko][2]
            if yy:
                he[ent_hot.get(f'{fr}|{ko[1] // 2}', 'u')].append(m[i])
            elif isspot[i]:
                se[find((fr, ko[1] // 2))].append(m[i])
        return {'R1': auc(m[y], m[isspot]), 'R2': auc(m[y], m[~y]), 'R1_entity': auc([np.mean(v) for v in he.values()], [np.mean(v) for v in se.values()]),
                'veto': auc(m[top][y[top]], m[top][~y[top]])}
    for arm, fns in ARMS.items():
        res = {}
        for s, fn in enumerate(fns):
            p = fn(f)
            res[f's{s}'] = metrics(ens([p], rows)) if p.exists() else None
        out['perseed'][arm][fl] = res
    for m in ('R1', 'R1_entity', 'veto', 'R2'):
        x = [(out['perseed']['4x'][fl][f's{s}'] or {}).get(m) for s in range(6)]
        yv = [(out['perseed']['2gsxb'][fl][f's{s}'] or {}).get(m) for s in range(6)]
        out['tests'][f'{fl}|{m}'] = {'4x': x, '2gsxb': yv, 'rank': ranksum(x, yv)}
T = out['tests']
prim = ['G04|R1', 'G03|R1']; guards = ['G02|R1', 'G02|veto', 'G04|R1', 'G03|R1']
ready = all(T[k]['rank'] is not None for k in set(prim + guards))
if ready:
    wins = [k for k in prim if T[k]['rank']['W'] >= 52 - 1e-9]
    losses = [k for k in guards if T[k]['rank']['W'] <= 26 + 1e-9]
    verdict = ('加量有用' if wins and not losses else ('分不出' if not wins and not losses else '有得有失或變差'))
    out['verdict'] = {'wins': wins, 'losses': losses, 'verdict': verdict}
else:
    out['verdict'] = {'pending': [k for k in set(prim + guards) if T[k]['rank'] is None]}
print(json.dumps(out, ensure_ascii=False))
