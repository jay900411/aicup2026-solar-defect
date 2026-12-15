# 經 stdin 送到 5090（只讀；11/29 加臂 1b 與現行配方留出 B0）：三種子集成（各種子名次平均）的留出讀數——臂 2（arm2_G{f}_s0..2）、2b-i（arm2b_2bi）、2e、2f；
# G03／G02／G04：R1、R2（s61）、實體 R1、否決 AUC（臂 0 前 2×熱點數）。2g 的關卡門檻取臂 2 與 2b-i 集成的較低者。
import csv, json, pathlib, sys, tempfile, collections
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


_cache = {}


def load_c(p):
    p = str(p)
    if p not in _cache:
        _cache[p] = load(p)
    return _cache[p]


def ens(paths, rows):
    out = []
    for p in paths:
        s = load_c(p); out.append(pct([s[ko] for ko in rows]))
    return np.mean(out, axis=0)


ARMS = {'2f': lambda f: [TMP / 'aicup_synth' / 'arm2b_2f' / f'arm2b_G{f}_s{s}_s61b.json' for s in '012'],
        '2gst': lambda f: [TMP / 'aicup_synth' / 'arm2b_2gst' / f'arm2b_G{f}_s{s}_s61b.json' for s in '012'],
        '2gsx': lambda f: [TMP / 'aicup_synth' / 'arm2b_2gsx' / f'arm2b_G{f}_s{s}_s61b.json' for s in '012'],
        '2gsxb': lambda f: [TMP / 'aicup_synth' / 'arm2b_2gsxb' / f'arm2b_G{f}_s{s}_s61b.json' for s in '012'],
        '2gsxb@s61': lambda f: [TMP / 'aicup_synth' / 'arm2b_2gsxb' / f'arm2b_G{f}_s{s}_s61.json' for s in '012'],
        '2gsx@s61': lambda f: [TMP / 'aicup_synth' / 'arm2b_2gsx' / f'arm2b_G{f}_s{s}_s61.json' for s in '012'],
        '1b': lambda f: [TMP / 'aicup_synth' / 'arm2b_1b' / f'arm2b_G{f}_s{s}_s61b.json' for s in '012'],
        '1b@s61': lambda f: [TMP / 'aicup_synth' / 'arm2b_1b' / f'arm2b_G{f}_s{s}_s61.json' for s in '012'],
        'B0（現行配方留出）': lambda f: sorted((ROOT / 'runs/research_20261119/lp').glob(f'ir_rect_noctx_lofo1_G{f}_s*_s61.json'))}
out = collections.defaultdict(dict)
for f in ('3', '2', '4'):
    fl = 'G0' + f
    base = load_c(sorted((ROOT / 'runs/research_20261119/lp').glob(f'ir_rect_noctx_lofo1_G{f}_s*_s61.json'))[0])
    rows = [ko for ko in base if man.get(ko, (None,))[0] == fl and man[ko][1] in ('hotspot', 'solar_panel')]
    y = np.array([man[ko][1] == 'hotspot' for ko in rows])
    isspot = np.array([(not yy) and ((ko[0], ko[1] // 2) in spot) for ko, yy in zip(rows, y)])
    a0 = ens(sorted((ROOT / 'runs/research_20261119/lp').glob(f'ir_rect_noctx_lofo1_G{f}_s*_s61.json')), rows)
    top = np.argsort(-a0, kind='mergesort')[:int(2 * y.sum())]
    for arm, fn in ARMS.items():
        m = ens(fn(f), rows)
        he, se = collections.defaultdict(list), collections.defaultdict(list)
        for i, (ko, yy) in enumerate(zip(rows, y)):
            fr = man[ko][2]
            if yy:
                he[ent_hot.get(f'{fr}|{ko[1] // 2}', 'u')].append(m[i])
            elif isspot[i]:
                r0 = find((fr, ko[1] // 2)); se[r0].append(m[i])
        out[arm][fl] = {'R1': auc(m[y], m[isspot]), 'R2': auc(m[y], m[~y]), 'R1_entity': auc([np.mean(v) for v in he.values()], [np.mean(v) for v in se.values()]),
                        'veto_auc_top2xhot': auc(m[top][y[top]], m[top][~y[top]])}
print(json.dumps(out))
