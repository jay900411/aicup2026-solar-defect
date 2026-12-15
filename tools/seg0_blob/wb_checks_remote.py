# 經 stdin 送到 5090（只讀，11/29 第二輪的三個檢查，wb 登記前）：
# ① G04 拆解：4x 對 2gsxb 的否決／R2（逐種子，名次和 W），全部列、拿掉主導的熱實體、拿掉「亮又平」的正常列、逐一拿掉每個熱實體；也算實體層級的否決與 R2。
# ② 落在「亮又平」區（段 0 尺度切片 p50 ≥188、p95−p50 ≤24）的訓練抽樣量：G04 折的訓練列，依來源（真實／合成各型）× 標籤，2gsxb 與 4x。
# ③ 機制讀數（亮又平的真實正常列在各留出航次的平均名次）先在現成分數上驗：臂 0、2r4、2gsxb、4x。
import csv, itertools, json, pathlib, re, sys, collections
import numpy as np
ROOT = pathlib.Path(sys.executable).parents[2]
SK = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
man = {(r['key'], int(r['obj'])): (r['group'], r['label'], r['frame']) for r in csv.DictReader(open(ROOT / 'data/derived/crops_rect/manifest_IR.csv', encoding='utf-8'))}
ent_hot = json.loads((ROOT / 'runs/research_20261125/hot_entities_gtidx.json').read_text(encoding='utf-8'))
s61b = SK / 'simhe_s61b'
sidx = {(r['key'], int(r['obj'])): int(r['idx']) for r in csv.DictReader(open(s61b / 'manifest_IR.csv', encoding='utf-8'))}
sarr = np.load(s61b / 'crops_IR.npy', mmap_mode='r')
P50, SPR = 188.0, 24.0


def stats_many(a):  # a: (n, H, W) uint8 → p50, p95−p50（只算 >8 的像素）
    g = a.astype(np.float32); g[g <= 8] = np.nan
    g = g.reshape(len(g), -1)
    p50 = np.nanpercentile(g, 50, axis=1); p95 = np.nanpercentile(g, 95, axis=1)
    return p50, p95 - p50


def pct(vals):
    v = np.asarray(vals, float); _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True); cs = np.cumsum(cnt)
    return ((cs - cnt + cs - 1) / 2.0)[inv] / max(len(v) - 1, 1)


def auc(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return None
    allv = np.concatenate([a, b]); _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    cs = np.cumsum(cnt); r = ((cs - cnt + cs - 1) / 2.0)[inv]
    return float((r[:len(a)].sum() - len(a) * (len(a) - 1) / 2) / (len(a) * len(b)))


def midranks(v):
    v = np.asarray(v, float); order = np.argsort(v, kind='mergesort'); r = np.empty(len(v)); i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1; i = j + 1
    return r


COMB = list(itertools.combinations(range(12), 6))


def ranksum(x, y):
    if any(v is None for v in list(x) + list(y)):
        return None
    r = midranks(list(x) + list(y)); W = float(r[:6].sum())
    ws = [float(r[list(c)].sum()) for c in COMB]
    return {'W': W, 'p_lo': round(sum(w <= W + 1e-9 for w in ws) / len(ws), 4)}


_cache = {}


def load(path):
    p = str(path)
    if p not in _cache:
        d = json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
        _cache[p] = {(k, int(e['obj'])): (float(e['lp_cls'][1]) if 'lp_cls' in e else float(np.log(max(e['p_cls'][1], 1e-12))))
                     for k, lst in d.items() for e in lst if int(e['obj']) % 2 == 0}
    return _cache[p]


ARMS = {'arm0': lambda f: sorted((ROOT / 'runs/research_20261119/lp').glob(f'ir_rect_noctx_lofo1_G{f}_s*_s61.json')),
        '2r4': lambda f: [SK / 'arm2b_2r4' / f'arm2b_G{f}_s{s}_s61b.json' for s in range(3)],
        '2gsxb': lambda f: [SK / 'arm2b_2gsxb' / f'arm2b_G{f}_s{s}_s61b.json' for s in range(3)] + [SK / 'arm2b_2gsxbc' / f'arm2b_G{f}_s{s}_s61b.json' for s in range(3, 6)],
        '4x': lambda f: [SK / 'arm2b_4x' / f'arm2b_G{f}_s{s}_s61b.json' for s in range(6)]}
out = {'probe': {}, 'g04': {}}
for f in ('4', '3', '2'):
    fl = 'G0' + f
    base = load(ARMS['arm0'](f)[0])
    rows = [ko for ko in base if man.get(ko, (None,))[0] == fl and man[ko][1] in ('hotspot', 'solar_panel')]
    y = np.array([man[ko][1] == 'hotspot' for ko in rows])
    p50, spr = stats_many(np.stack([np.asarray(sarr[sidx[ko], 0]) for ko in rows]))
    nm = ~y
    probe = nm & (p50 >= np.percentile(p50[nm], 90)) & (spr <= np.median(spr[nm]))
    bf = nm & (p50 >= P50) & (spr <= SPR)
    per = {}
    for arm, fn in ARMS.items():
        per[arm] = [float(np.mean(pct([load(p)[ko] for ko in rows])[probe])) for p in fn(f)]
    out['probe'][fl] = {'n_probe': int(probe.sum()), 'n_brightflat_normals': int(bf.sum()), 'n_normals': int(nm.sum()),
                        'mean_rank': {a: [round(v, 3) for v in vs] for a, vs in per.items()},
                        '4x_vs_2gsxb': ranksum(per['4x'], per['2gsxb'])}
    if f != '4':
        continue
    a0 = np.mean([pct([load(p)[ko] for ko in rows]) for p in ARMS['arm0'](f)], axis=0)
    top = np.argsort(-a0, kind='mergesort')[:int(2 * y.sum())]
    intop = np.zeros(len(rows), bool); intop[top] = True
    ent = np.array([ent_hot.get(f'{man[ko][2]}|{ko[1] // 2}', 'u') if yy else '' for ko, yy in zip(rows, y)])
    ents = sorted(set(ent[y]))
    M = {arm: [pct([load(p)[ko] for ko in rows]) for p in ARMS[arm](f)] for arm in ('2gsxb', '4x')}

    def readouts(mask):
        res = {}
        for arm in ('2gsxb', '4x'):
            vs, r2 = [], []
            for m in M[arm]:
                t = intop & mask
                vs.append(auc(m[t & y], m[t & ~y])); r2.append(auc(m[mask & y], m[mask & ~y]))
            res[arm] = {'veto': vs, 'R2': r2}
        return {'veto_W': ranksum(res['4x']['veto'], res['2gsxb']['veto']), 'R2_W': ranksum(res['4x']['R2'], res['2gsxb']['R2']),
                'veto_mean': {a: round(float(np.mean(res[a]['veto'])), 3) for a in res}, 'R2_mean': {a: round(float(np.mean(res[a]['R2'])), 3) for a in res}}
    # 主導實體＝4x 減 2gsxb 平均名次下降最多的 12 個熱點列裡最常見的實體
    dd = np.mean(M['4x'], axis=0) - np.mean(M['2gsxb'], axis=0)
    fell = [i for i in sorted(np.nonzero(y & intop)[0], key=lambda i: dd[i])[:12]]
    dom = collections.Counter(ent[i] for i in fell).most_common(1)[0]
    allm = np.ones(len(rows), bool)
    g = {'n_hot_entities': len(ents), 'hot_rows_per_entity': {e: int((ent == e).sum()) for e in ents}, 'dominant_entity': dom,
         'full': readouts(allm), 'no_dominant': readouts(ent != dom[0]), 'no_brightflat_normals': readouts(~bf),
         'leave_one_entity': {e: (lambda r: (r['veto_W']['W'], r['R2_W']['W']))(readouts(ent != e)) for e in ents}}
    # 實體層級：每個熱實體的平均分 vs 候選正常列（否決）／全部正常列（R2），逐種子
    ev = {}
    for arm in ('2gsxb', '4x'):
        vv, rr = [], []
        for m in M[arm]:
            he = [float(np.mean(m[(ent == e) & intop])) for e in ents if ((ent == e) & intop).any()]
            hr = [float(np.mean(m[ent == e])) for e in ents]
            vv.append(auc(he, m[intop & ~y])); rr.append(auc(hr, m[~y]))
        ev[arm] = {'veto_ent': vv, 'R2_ent': rr}
    g['entity_level'] = {'veto_ent_W': ranksum(ev['4x']['veto_ent'], ev['2gsxb']['veto_ent']), 'R2_ent_W': ranksum(ev['4x']['R2_ent'], ev['2gsxb']['R2_ent']),
                         'veto_ent_mean': {a: round(float(np.mean(ev[a]['veto_ent'])), 3) for a in ev}, 'R2_ent_mean': {a: round(float(np.mean(ev[a]['R2_ent'])), 3) for a in ev}}
    out['g04'] = g
# ② 亮又平區的抽樣量（G04 折訓練列；段 0 尺度那份，已加模糊）
sys.path.insert(0, str(REL / 'src'))
from spkit.train_cls import load_manifest, split_rows  # noqa: E402
X = SK / 'merged4x_s61'
rows4 = load_manifest(str(X / 'manifest_IR.csv'))
arr4 = np.load(X / 'crops_IR.npy', mmap_mode='r')
NB = 63461
P5, S5 = np.zeros(len(rows4)), np.zeros(len(rows4))
for a in range(0, len(rows4), 4000):
    b = min(a + 4000, len(rows4)); p, s_ = stats_many(np.asarray(arr4[a:b, 0])); P5[a:b] = p; S5[a:b] = s_
tr, _ = split_rows(rows4, str(ROOT / 'data/supplement/SolarDefectDataset_supplement/train_groups.csv'), '4', 'json', False, str(ROOT / 'data/derived/split_by_flight.json'))
tri = {int(r['idx']) for r in tr}
reg = (P5 >= P50) & (S5 <= SPR)


def src(r):
    if r['group'] == 'EXT':
        return re.sub(r'\d+', '#', r['key'].split('/')[-1])
    return 'real_' + ('hot' if r['label'] == 'hotspot' else 'neg')


tab = {}
for arm in ('2gsxb', '4x'):
    c = collections.Counter(); call = collections.Counter()
    for r in rows4:
        i = int(r['idx'])
        if i not in tri or (arm == '2gsxb' and i >= NB):
            continue
        hot = r['label'] == 'hotspot'; syn = r['group'] == 'EXT'
        w = (8.0 if hot else 1.0) if (arm == '2gsxb' or not syn) else ((8.0 if hot else 1.0) / 4.0)
        call[(src(r), r['label'])] += w
        if reg[i]:
            c[(src(r), r['label'])] += w
    tab[arm] = {'in_region': {f'{a}|{b}': round(v, 1) for (a, b), v in sorted(c.items(), key=lambda x: -x[1])},
                'region_hot_mass': round(sum(v for (a, b), v in c.items() if b == 'hotspot'), 1),
                'region_neg_mass': round(sum(v for (a, b), v in c.items() if b != 'hotspot'), 1),
                'total_hot_mass': round(sum(v for (a, b), v in call.items() if b == 'hotspot'), 1),
                'total_neg_mass': round(sum(v for (a, b), v in call.items() if b != 'hotspot'), 1)}
out['region_mass_G04fold_s61'] = tab
out['region_def'] = {'p50_ge': P50, 'spread_le': SPR}
print(json.dumps(out, ensure_ascii=False))
