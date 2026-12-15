# 經 stdin 送到 5090（只讀，11/29 第三輪檢查 1、3）：各臂在 G04（與 G02）留出的實體層級否決／R2，
# 看 2f（唯一在段 0 實測有判斷力的合成臂）在 G04 是靠近 2gsxb 還是 4x——決定 G04 否決是不是段 0 判斷力的代理。
# 每臂用找得到的種子檔；s61b（加模糊）優先，另算 s61（不加模糊）版給沒有 s61b 的臂對照。
import csv, json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(sys.executable).parents[2]
SK = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
man = {(r['key'], int(r['obj'])): (r['group'], r['label'], r['frame']) for r in csv.DictReader(open(ROOT / 'data/derived/crops_rect/manifest_IR.csv', encoding='utf-8'))}
ent_hot = json.loads((ROOT / 'runs/research_20261125/hot_entities_gtidx.json').read_text(encoding='utf-8'))
_cache = {}


def load(path):
    p = str(path)
    if p not in _cache:
        d = json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
        _cache[p] = {(k, int(e['obj'])): (float(e['lp_cls'][1]) if 'lp_cls' in e else float(np.log(max(e['p_cls'][1], 1e-12))))
                     for k, lst in d.items() for e in lst if int(e['obj']) % 2 == 0}
    return _cache[p]


def pct(vals):
    v = np.asarray(vals, float); _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True); cs = np.cumsum(cnt)
    return ((cs - cnt + cs - 1) / 2.0)[inv] / max(len(v) - 1, 1)


def auc(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    allv = np.concatenate([a, b]); _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    cs = np.cumsum(cnt); r = ((cs - cnt + cs - 1) / 2.0)[inv]
    return float((r[:len(a)].sum() - len(a) * (len(a) - 1) / 2) / (len(a) * len(b)))


inv = {}
for d in sorted(SK.glob('arm*')):
    for suf in ('s61b', 's61'):
        fs = sorted(d.glob(f'*G4_s*_{suf}.json'))
        if fs:
            inv.setdefault(d.name, {})[suf] = [p.name for p in fs]
out = {'inventory': inv, 'g04': {}, 'g02': {}}
for f, key in (('4', 'g04'), ('2', 'g02')):
    fl = 'G0' + f
    base_paths = sorted((ROOT / 'runs/research_20261119/lp').glob(f'ir_rect_noctx_lofo1_G{f}_s*_s61.json'))
    base = load(base_paths[0])
    rows = [ko for ko in base if man.get(ko, (None,))[0] == fl and man[ko][1] in ('hotspot', 'solar_panel')]
    y = np.array([man[ko][1] == 'hotspot' for ko in rows])
    a0 = np.mean([pct([load(p)[ko] for ko in rows]) for p in base_paths], axis=0)
    top = np.argsort(-a0, kind='mergesort')[:int(2 * y.sum())]
    intop = np.zeros(len(rows), bool); intop[top] = True
    ent = np.array([ent_hot.get(f'{man[ko][2]}|{ko[1] // 2}', 'u') if yy else '' for ko, yy in zip(rows, y)])
    ents = sorted(set(ent[y]))

    def ent_metrics(m):
        he = [float(np.mean(m[(ent == e) & intop])) for e in ents if ((ent == e) & intop).any()]
        hr = [float(np.mean(m[ent == e])) for e in ents]
        return auc(he, m[intop & ~y]), auc(hr, m[~y]), auc(m[intop & y], m[intop & ~y]), auc(m[y], m[~y])
    arms = {'arm0': {'s61': [str(p) for p in base_paths]}}
    for d, v in inv.items():
        for suf in ('s61b', 's61'):
            fs = sorted((SK / d).glob(f'*G{f}_s*_{suf}.json'))
            if fs:
                arms.setdefault(d, {})[suf] = [str(p) for p in fs]
    for extra in ('arm2b_2gsxbc',):
        pass
    res = {}
    for name, sv in arms.items():
        for suf, paths in sv.items():
            vals = [ent_metrics(pct([load(p)[ko] for ko in rows])) for p in paths]
            res[f'{name}|{suf}'] = {'n_seeds': len(vals), 'veto_ent': [round(v[0], 3) for v in vals], 'R2_ent': [round(v[1], 3) for v in vals],
                                    'veto_row': [round(v[2], 3) for v in vals], 'R2_row': [round(v[3], 3) for v in vals]}
    out[key] = {'n_hot_entities': len(ents), 'arms': res}
print(json.dumps(out, ensure_ascii=False))
