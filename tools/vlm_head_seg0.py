# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行（只用 CPU）。前面可加一行設定，例如
#   FEATS = ['last_L24']; DIMS = (32,); CS = (0.1,); WRITE = True; OUT_NAME = 'head_batch.json'
# 段 0 熱點：在 VLM 的內部表示（runs/vlm_feat_seg0_r1）上訓練判斷頭，標籤是公開量到的 9 群命中率（帶層級比例）。
#   - 軟標籤：每片模組取它所屬「最具體」那群的命中率；B 拿掉的 105 個（0.18）是從 CNN≥0.05、VLM 同意帶、11/11 新增
#     三群挑出的，所以三群其餘模組的命中率依實測扣除後重算。簡單負樣本（CNN、VLM、相對溫度都低）給 0.02。
#   - 模型：特徵標準化 → PCA → 邏輯迴歸，用「正負各一份、權重＝軟標籤」做交叉熵。
#   - 檢驗：每一群都做「整群拿掉重訓、預測該群平均」（拿掉一群檢驗）；另檢驗 A 對 v12 的淨增（實測 +16.1）。
#   - 以 B 為底（熱點 0.63665、P＝1,041），只動段 0：預測命中率高於損益平衡的加入、低於的拿掉，反覆到穩定。
# 只用帶層級的公開量測與我們自己的預測，不逐個使用任何標註；也不讀任何標註。
import collections, json, math, os, pathlib, sys, time
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
from spkit.ir_band_selection import anchor_threshold, select_band, select_vlm_band  # noqa: E402

FEATS = globals().get('FEATS') or ['last_L12', 'last_L18', 'last_L24', 'last_L30', 'last_L36', 'img_L18']
DIMS = globals().get('DIMS') or (16, 64)
CS = globals().get('CS') or (0.01, 0.1, 1.0)
EXTRA = globals().get('EXTRA', False)  # 也加入 CNN、零樣本、相對溫度三個純量
WRITE = globals().get('WRITE', False)
FEAT_DIR = ROOT/'runs/vlm_feat_seg0_r1'
G, PB, HOTB, EASY_RATE = 1215, 1041, 0.63665, 0.02
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
det_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det = det_doc['pred']
colored = {k: v['colored'] for k, v in det_doc['raw'].items()}
cls = load(ROOT/'runs/submit/v5c/cls_ir.json'); rel_doc = load(ROOT/'runs/submit/v3/relhot_ir.json')
vlm = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']
v5c = load(ROOT/'runs/submit/v5c/submission.json'); v10 = load(ROOT/'runs/submit/v10/submission.json')
cnn = {k: {int(o['obj']): o['p_cls'][1] for o in v} for k, v in cls.items()}
rel = {k: {int(o['obj']): o['p_rel'] for o in v} for k, v in rel_doc.items()}
index = [tuple(x) for x in load(FEAT_DIR/'index.json')]
pos = {ki: n for n, ki in enumerate(index)}

chosen = lambda p: {(k, int(x['obj'])) for k, rows in p.items() for x in rows if x['p_det'] == 1.0}
t = anchor_threshold(det, cls, colored, vlm, quantile=0.2)
top = {cap: chosen(select_vlm_band(det, cls, rel_doc, colored, vlm, threshold=t, cnn_high=0.001, rel_max=0.5, cap=cap, min_size=100)[0])
       for cap in (400, 800, 1200)}
low = chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.01, cnn_high=0.05)) | \
    chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.001, cnn_high=0.01))
dis = {(k, i) for k, i in low if vlm[k][i] < t}
vlm2, band3, v9d = top[800] - top[400], top[1200] - top[800], top[400]
v9c = chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.0, cnn_high=0.001, rel_min=0.5))
st129 = {(k, int(i)) for k, i in load(ROOT/'runs/selftrain_seg0_r2/file3_candidates.json')['positions']} - dis - vlm2 - band3
nb = load(ROOT/'runs/selftrain_seg0_r2/next_batch.json')
rem321 = {(k, int(i)) for k, i in nb['remove']}; add100 = {(k, int(i)) for k, i in nb['add']}
rm216, rm105 = rem321 & v9d, rem321 - v9d
c210 = {(k, int(i)) for k, i in load(ROOT/'runs/featmodel_seg0_r1/c_batch_final.json')['add']}
if (len(st129), len(rm216), len(rm105), len(add100), len(c210)) != (129, 216, 105, 100, 210):
    raise SystemExit('set reconstruction mismatch')
c05 = {(k, i) for k in det for i, o in enumerate(v5c[k]) if o['label'] == 'hotspot' and colored[k]}
agree = low - dis
S = lambda s: {ki for ki in s if ki in pos}
BANDS = {'c05': (S(c05), 0.82), 'agree': (S(agree), 0.616), 'dis': (S(dis), 0.189), 'vlm2': (S(vlm2), 0.092), 'v9c': (S(v9c), 0.26),
         'v9d': (S(v9d), 0.33), 'st129': (S(st129), 0.445), 'rm105': (S(rm105), 0.180), 'c210': (S(c210), 0.200)}
PRIORITY = ['rm105', 'c210', 'st129', 'dis', 'vlm2', 'v9c', 'agree', 'v9d', 'c05']
# 三個母群扣掉 rm105 之後的命中率
adj = {}
for n in ('c05', 'agree', 'st129'):
    s, r = BANDS[n]; k = len(s & BANDS['rm105'][0])
    adj[n] = (r * len(s) - 0.18 * k) / max(len(s) - k, 1)
easy = {ki for ki in pos if cnn[ki[0]][ki[1]] < 0.001 and vlm[ki[0]][ki[1]] < 0.3 and rel[ki[0]][ki[1]] < 0.5}


def targets(skip=None):
    tgt = {}
    for n in PRIORITY:
        if n == skip:
            continue
        s, r = BANDS[n]
        for ki in s:
            if skip is not None and ki in BANDS[skip][0]:
                continue
            if ki not in tgt:
                tgt[ki] = adj.get(n, r)
    rs = np.random.default_rng(0)
    pool = sorted(easy - set(tgt) - (BANDS[skip][0] if skip else set()))
    for ki in (pool if len(pool) <= 3000 else [pool[j] for j in rs.choice(len(pool), 3000, replace=False)]):
        tgt[ki] = EASY_RATE
    return tgt


lg = lambda x: math.log(min(max(x, 1e-5), 1 - 1e-5) / (1 - min(max(x, 1e-5), 1 - 1e-5)))
extra = np.array([[lg(cnn[k][i]), lg(vlm[k][i]), rel[k][i]] for k, i in index], np.float32)


def fit_predict(Z, tgt):
    rows = [pos[ki] for ki in tgt]; y = np.array([tgt[ki] for ki in tgt])
    X2 = np.concatenate([Z[rows], Z[rows]]); y2 = np.concatenate([np.ones(len(rows)), np.zeros(len(rows))])
    w2 = np.concatenate([y, 1 - y])
    m = LogisticRegression(C=C, max_iter=3000)
    m.fit(X2, y2, sample_weight=w2)
    return m.predict_proba(Z)[:, 1]


report = {'adjusted_rates': {k: round(v, 3) for k, v in adj.items()}, 'easy_n': len(easy), 'configs': {}}
best = None
for feat in FEATS:
    F = np.load(FEAT_DIR/f'{feat}.npy').astype(np.float32)
    if not np.isfinite(F).all():
        raise SystemExit(f'nonfinite features in {feat}')
    Fs = StandardScaler().fit_transform(F)
    for d in DIMS:
        Z0 = PCA(n_components=d, random_state=0).fit_transform(Fs)
        Z = np.concatenate([Z0 / Z0[:, :1].std(), extra], 1) if EXTRA else Z0
        Z = StandardScaler().fit_transform(Z)
        for C in CS:
            t0 = time.time()
            p_full = fit_predict(Z, targets())
            fitted = {n: round(float(p_full[[pos[ki] for ki in s]].mean()), 3) for n, (s, r) in BANDS.items()}
            loo = {}
            for n, (s, r) in BANDS.items():
                p = fit_predict(Z, targets(skip=n))
                loo[n] = round(abs(float(p[[pos[ki] for ki in s]].mean()) - r), 3)
            a_net = float(p_full[[pos[ki] for ki in add100]].sum() - p_full[[pos[ki] for ki in rm216]].sum())
            key = f'{feat}|d{d}|C{C}' + ('|extra' if EXTRA else '')
            score = max(loo.values())
            report['configs'][key] = {'loo_abs_err': loo, 'max_loo': score, 'mean_loo': round(float(np.mean(list(loo.values()))), 3),
                                      'fit': fitted, 'A_net_pred': round(a_net, 1), 'sec': round(time.time() - t0, 1)}
            print(json.dumps({key: {'max_loo': score, 'mean_loo': report['configs'][key]['mean_loo'], 'loo': loo, 'A_net': round(a_net, 1)}}), flush=True)
            if best is None or score < best[0]:
                best = (score, key, p_full)

score, key, p = best
report['best'] = key
pk = {ki: float(p[pos[ki]]) for ki in index}
v10_hot = {(k, i) for k in det for i, o in enumerate(v10[k]) if o['label'] == 'hotspot'}
H = {ki for ki in ((v10_hot - dis) | st129 | add100) - rem321 if ki in pk}
Sx, Pn = HOTB * (PB + G) / 2, PB
add, rem = set(), set()
for _ in range(20):
    changed = False; f1 = 2 * Sx / (Pn + G)
    for ki in sorted((ki for ki in pk if ki not in H and ki not in add), key=lambda ki: -pk[ki]):
        if pk[ki] <= f1 / 2:
            break
        add.add(ki); Sx += pk[ki]; Pn += 1; f1 = 2 * Sx / (Pn + G); changed = True
    for ki in sorted((ki for ki in H if ki not in rem), key=lambda ki: pk[ki]):
        if pk[ki] >= f1 / 2:
            break
        rem.add(ki); Sx -= pk[ki]; Pn -= 1; f1 = 2 * Sx / (Pn + G); changed = True
    if not changed:
        break
srcs = (('c05', c05), ('agree', agree), ('st129', st129), ('add100', add100), ('dis', dis), ('vlm2', vlm2), ('band3', band3),
        ('v9c', v9c), ('v9d', v9d), ('c210', c210))
src = lambda ki: next((n for n, s in srcs if ki in s), 'other')
f1 = 2 * Sx / (Pn + G)
report['from_B'] = {'add': len(add), 'remove': len(rem), 'add_by_source': dict(collections.Counter(src(k) for k in add)),
                    'remove_by_source': dict(collections.Counter(src(k) for k in rem)),
                    'add_rate': round(sum(pk[k] for k in add) / max(len(add), 1), 3), 'remove_rate': round(sum(pk[k] for k in rem) / max(len(rem), 1), 3),
                    'expected_hotspot': round(f1, 4), 'expected_total_gain_over_B': round(0.7 * (f1 - HOTB) / 3, 4)}
if WRITE:
    out = FEAT_DIR/(globals().get('OUT_NAME') or 'head_batch.json')
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    out.write_text(json.dumps({'config': key, 'add': sorted([k, i] for k, i in add), 'remove': sorted([k, i] for k, i in rem),
                               'p': {f'{k}|{i}': round(v, 5) for (k, i), v in pk.items()}}, ensure_ascii=False), encoding='utf-8')
    report['written'] = str(out.relative_to(ROOT))
print(json.dumps({'best': key, 'best_cfg': report['configs'][key], 'adjusted_rates': report['adjusted_rates'], 'from_B': report['from_B'],
                  'written': report.get('written')}, ensure_ascii=False, indent=1))
