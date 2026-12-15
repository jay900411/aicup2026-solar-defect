# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（只用 CPU）。前面加一行設定，例如
#   SCORES = 'runs/vlm_train_ir_r1/seg0_scores.json'; KIND = 'logit'; WRITE = False; OUT = 'runs/vlm_train_ir_r1/batch_from_B.json'
# 段 0 任一組分數的獨立檢驗（9 群公開量測都沒有參與該分數的訓練時才算獨立）：
#   1. 9 群的平均分數與實測命中率的等級相關（Spearman）。
#   2. 兩參數校準 p＝sigmoid(a＋b·x)（x＝logit 或機率的 logit），對 9 群擬合，逐群留一檢驗；另檢驗 A 對 v12 淨增（實測 +16.1）。
#   3. 以 B（熱點 0.63665、P＝1,041）為底只動段 0：校準機率高於損益平衡的加入、低於的拿掉，反覆到穩定；列出來源分布。
# 採用門檻（看結果前登記）：Spearman ≥0.85、留一最大誤差 ≤0.10、A 淨增留一誤差 ≤10、預估總分 ≥+0.005，
#   而且加入的熱點來自已實測多為錯的群（B 拿掉的 105、物理量 210、VLM 不同意、VLM 第二帶）不超過三成。
# 只用帶層級的公開量測與我們自己的預測，不逐個使用任何測試標註。
import collections, json, os, pathlib, sys
import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
from spkit.ir_band_selection import anchor_threshold, select_band, select_vlm_band  # noqa: E402

SCORES = globals()['SCORES']; KIND = globals().get('KIND', 'logit'); WRITE = globals().get('WRITE', False)
G, PB, HOTB = 1215, 1041, 0.63665
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
raw = load(ROOT/SCORES)
if raw and isinstance(next(iter(raw.values())), list):  # classify_crops 的格式：{影像鍵: [{obj, p_cls: [正常, 熱點, ...]}]}，取熱點機率
    KIND = 'prob'
    seg0_keys = set(load(ROOT/'runs/selftrain_seg0_r2/summary.json')['fold_of_frame'])
    sc = {(k, int(o['obj'])): float(o['p_cls'][1]) for k, rows in raw.items() if k in seg0_keys for o in rows}
else:
    sc = {(k, int(i)): float(v) for k, d in raw.items() for i, v in d.items()}
lg = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6) / (1 - np.clip(x, 1e-6, 1 - 1e-6)))
det_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det = det_doc['pred']
colored = {k: v['colored'] for k, v in det_doc['raw'].items()}
cls = load(ROOT/'runs/submit/v5c/cls_ir.json'); rel_doc = load(ROOT/'runs/submit/v3/relhot_ir.json')
vlm = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']
v5c = load(ROOT/'runs/submit/v5c/submission.json'); v10 = load(ROOT/'runs/submit/v10/submission.json')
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
c05 = {(k, i) for k in det for i, o in enumerate(v5c[k]) if o['label'] == 'hotspot' and colored[k]}
agree = low - dis
keys = sorted(sc); X = np.array([sc[ki] for ki in keys]); X = X if KIND == 'logit' else lg(X)
pos = {ki: n for n, ki in enumerate(keys)}
SECOND = globals().get('SECOND', '')  # 第二特徵：'vlm_zero_shot'＝VLM 零樣本機率；否則為 {影像鍵: {物件序: logit}} 的分數檔
if SECOND == 'vlm_zero_shot':
    X2 = lg(np.array([vlm[k][i] for k, i in keys]))
elif SECOND:
    s2 = load(ROOT/SECOND); X2 = np.array([float(s2[k][str(i)]) for k, i in keys])
F = np.stack([X, X2], 1) if SECOND else X[:, None]
NP = 1 + F.shape[1]
S = lambda s: np.array([pos[ki] for ki in s if ki in pos], int)
BANDS = {'c05': (S(c05), 0.82), 'agree': (S(agree), 0.616), 'dis': (S(dis), 0.189), 'vlm2': (S(vlm2), 0.092), 'v9c': (S(v9c), 0.26),
         'v9d': (S(v9d), 0.33), 'st129': (S(st129), 0.445), 'rm105': (S(rm105), 0.180), 'c210': (S(c210), 0.200)}
A_add, A_rm = S(add100), S(rm216)
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -50, 50)))


pr = lambda th, ix: sig(th[0] + F[ix] @ th[1:])
# 額外的淨增約束（11/13）：某一份上傳相對前一份的實測淨命中數（加入的命中－拿掉的命中，TIoU 加權），和 A 淨增同樣處理。
#   NET_CONSTRAINTS = [{'name': ..., 'batch': '{add, remove} 的 JSON', 'net_hits': 實測淨命中數, 'scale': 100.0}]
NET = []
for spec in globals().get('NET_CONSTRAINTS') or []:
    bt = load(ROOT/spec['batch'])
    NET.append((spec.get('name', 'net'), S({(k, int(i)) for k, i in bt['add']}), S({(k, int(i)) for k, i in bt['remove']}),
                float(spec['net_hits']), float(spec.get('scale', 100.0))))
# 群內挑選檢驗（11/13 登記的第 2 層門檻）：FIT_A_NET=False 時校準只用 9 群擬合；HOLDOUT_NETS 的批次只拿來預測、從不擬合。
#   HOLDOUT_NETS = [{'name': 'file2', 'batch': '{add, remove} 的 JSON（相對 B）', 'net_hits': -34.7}]
FIT_A_NET = globals().get('FIT_A_NET', True)
HOLD = []
for spec in globals().get('HOLDOUT_NETS') or []:
    bt = load(ROOT/spec['batch'])
    ad_s, rm_s = {(k, int(i)) for k, i in bt['add']}, {(k, int(i)) for k, i in bt['remove']}
    HOLD.append((spec['name'], S(ad_s), S(rm_s), float(spec['net_hits']), len(ad_s), len(rm_s)))


def loss(th, skip=None):
    e = sum(len(ix) * (float(pr(th, ix).mean()) - r) ** 2 for n, (ix, r) in BANDS.items() if n != skip and len(ix))
    if FIT_A_NET and skip != 'A_net':
        e += ((float(pr(th, A_add).sum() - pr(th, A_rm).sum()) - 16.1) ** 2) / 100.0
    for name, ad, rm, net, scale in NET:
        if skip != name:
            e += ((float(pr(th, ad).sum() - pr(th, rm).sum()) - net) ** 2) / scale
    return e


def fit(skip=None):
    best = None
    starts = ((-2, 0.5), (-1, 1), (0, 0.3), (-3, 2), (-1, 0.1)) if NP == 2 else \
        ((-2, 0.5, 0.5), (-1, 1, 0), (0, 0.3, 0.3), (-3, 2, 1), (-1, 0.1, 0.1), (-2, 0.3, 1))
    for st in starts:
        r = minimize(loss, np.array(st, float), args=(skip,), method='Nelder-Mead', options={'maxiter': 6000, 'xatol': 1e-6, 'fatol': 1e-10})
        if best is None or r.fun < best.fun:
            best = r
    return best.x


th = fit()
lin = F @ th[1:]  # 排序檢查用的是擬合後的線性預測子；單一特徵時等同原分數
means = {n: round(float(lin[ix].mean()), 4) for n, (ix, r) in BANDS.items()}
rho = float(spearmanr([means[n] for n in BANDS], [r for _, r in BANDS.values()]).correlation)
loo = {}
for n, (ix, r) in BANDS.items():
    tn = fit(n); loo[n] = round(abs(float(pr(tn, ix).mean()) - r), 3)
ta = fit('A_net')
a_loo = round(abs(float(pr(ta, A_add).sum() - pr(ta, A_rm).sum()) - 16.1), 1)
net_report = {}
for name, ad, rm, net, scale in NET:  # 每個額外淨增約束：全擬合的預測與留一誤差
    tn = fit(name)
    net_report[name] = {'measured': net, 'pred_full': round(float(pr(th, ad).sum() - pr(th, rm).sum()), 1),
                        'loo_err': round(abs(float(pr(tn, ad).sum() - pr(tn, rm).sum()) - net), 1)}
holdout_report = {}
for name, ad, rm, net, n_ad, n_rm in HOLD:  # 只預測、不擬合；有分數的位置數也列出（缺分數的位置不計入預測）
    pa, pm = float(pr(th, ad).sum()), float(pr(th, rm).sum())
    holdout_report[name] = {'measured': net, 'pred': round(pa - pm, 1), 'err': round(pa - pm - net, 1), 'pred_add_hits': round(pa, 1),
                            'pred_rm_hits': round(pm, 1), 'scored_add': f'{len(ad)}/{n_ad}', 'scored_rm': f'{len(rm)}/{n_rm}'}
if not FIT_A_NET:
    holdout_report['A_net'] = {'measured': 16.1, 'pred': round(float(pr(th, A_add).sum() - pr(th, A_rm).sum()), 1),
                               'err': round(float(pr(th, A_add).sum() - pr(th, A_rm).sum()) - 16.1, 1)}
p = sig(th[0] + F @ th[1:]); pk = {ki: float(p[pos[ki]]) for ki in keys}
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
srcs = (('c05', c05), ('agree', agree), ('st129', st129), ('add100', add100), ('rm105', rm105), ('c210', c210), ('dis', dis), ('vlm2', vlm2),
        ('band3', band3), ('v9c', v9c), ('v9d', v9d))
src = lambda ki: next((n for n, s in srcs if ki in s), 'other')
f1 = 2 * Sx / (Pn + G)
bad = sum(1 for k in add if src(k) in ('rm105', 'c210', 'dis', 'vlm2'))
gain = 0.7 * (f1 - HOTB) / 3
passed = rho >= 0.85 and max(loo.values()) <= 0.10 and a_loo <= 10 and gain >= 0.005 and bad <= 0.3 * max(len(add), 1)
rep = {'scores': SCORES, 'band_mean_score': means, 'spearman': round(rho, 3), 'calib_ab': [round(float(v), 4) for v in th],
       'fit': {n: round(float(pr(th, ix).mean()), 3) for n, (ix, r) in BANDS.items()}, 'loo_abs_err': loo, 'max_loo': max(loo.values()),
       'A_net_pred': round(float(pr(th, A_add).sum() - pr(th, A_rm).sum()), 1), 'A_net_loo_err': a_loo, 'net_constraints': net_report, 'second': SECOND,
       'fit_A_net': FIT_A_NET, 'holdout_nets': holdout_report,
       'from_B': {'add': len(add), 'remove': len(rem), 'add_by_source': dict(collections.Counter(src(k) for k in add)),
                  'remove_by_source': dict(collections.Counter(src(k) for k in rem)), 'add_from_measured_bad': bad,
                  'add_rate': round(sum(pk[k] for k in add) / max(len(add), 1), 3), 'remove_rate': round(sum(pk[k] for k in rem) / max(len(rem), 1), 3),
                  'expected_hotspot': round(f1, 4), 'expected_total_gain_over_B': round(gain, 4)},
       'passes_registered_gate': passed}
if WRITE:
    out = ROOT/globals()['OUT']
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    out.write_text(json.dumps({'scores': SCORES, 'calib_ab': [float(v) for v in th], 'add': sorted([k, i] for k, i in add),
                               'remove': sorted([k, i] for k, i in rem)}, ensure_ascii=False), encoding='utf-8')
    rep['written'] = str(out.relative_to(ROOT))
print(json.dumps(rep, ensure_ascii=False, indent=1))
