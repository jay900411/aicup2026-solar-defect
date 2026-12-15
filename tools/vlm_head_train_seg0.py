# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（只用 CPU）。前面可加一行設定，例如
#   FEATS = ['last_L24']; DIMS = (64,); CS = (0.1,); WRITE = True
# 段 0 熱點判斷頭第二版：只用「訓練集真標註」訓練（runs/vlm_feat_train_ir_r1，灰階依測試偽彩色分布上色後抽的 VLM 特徵），
# 段 0 的 9 群公開量測完全不參與訓練，全部當檢驗：
#   1. 跨場域：在訓練集各群輪流保留（有熱點的群），量保留群的 AUC。
#   2. 段 0 排序：9 群的平均分數，和實測命中率的等級相關（Spearman）。
#   3. 段 0 校準：p＝sigmoid(a＋b·logit(分數)) 只有兩個參數，對 9 群擬合並逐群留一檢驗；另檢驗 A 對 v12 淨增（實測 +16.1）。
#   4. 以 B 為底（熱點 0.63665、P＝1,041）只動段 0：校準機率高於損益平衡的加入、低於的拿掉。
# PCA 以訓練與段 0 的特徵一起擬合（不用任何標註）。只用帶層級的公開量測與我們自己的預測，不逐個使用任何測試標註。
import collections, json, math, os, pathlib, sys, time
import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
from spkit.ir_band_selection import anchor_threshold, select_band, select_vlm_band  # noqa: E402

FEATS = globals().get('FEATS') or ['last_L12', 'last_L18', 'last_L24', 'last_L30', 'last_L36', 'img_L18']
DIMS = globals().get('DIMS') or (32, 128)
CS = globals().get('CS') or (0.01, 0.1)
WRITE = globals().get('WRITE', False)
TR, TE = ROOT/'runs/vlm_feat_train_ir_r1', ROOT/'runs/vlm_feat_seg0_r1'
G, PB, HOTB = 1215, 1041, 0.63665
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
tr_index = load(TR/'index.json'); te_index = [tuple(x) for x in load(TE/'index.json')]
y = np.array([x[2] == 'hotspot' for x in tr_index]); grp = np.array([x[3] for x in tr_index])
pos = {ki: n for n, ki in enumerate(te_index)}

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
S = lambda s: [pos[ki] for ki in s if ki in pos]
BANDS = {'c05': (S(c05), 0.82), 'agree': (S(agree), 0.616), 'dis': (S(dis), 0.189), 'vlm2': (S(vlm2), 0.092), 'v9c': (S(v9c), 0.26),
         'v9d': (S(v9d), 0.33), 'st129': (S(st129), 0.445), 'rm105': (S(rm105), 0.180), 'c210': (S(c210), 0.200)}
A_add, A_rm = S(add100), S(rm216)
lg = lambda x: np.log(np.clip(x, 1e-5, 1 - 1e-5) / (1 - np.clip(x, 1e-5, 1 - 1e-5)))
sig = lambda z: 1 / (1 + np.exp(-z))


def calib(score):
    X = lg(score)

    def loss(th, skip=None):
        e = sum(len(ix) * (float(sig(th[0] + th[1] * X[ix]).mean()) - r) ** 2 for n, (ix, r) in BANDS.items() if n != skip and ix)
        if skip != 'A_net':
            e += ((float(sig(th[0] + th[1] * X[A_add]).sum() - sig(th[0] + th[1] * X[A_rm]).sum()) - 16.1) ** 2) / 100.0
        return e

    def fit(skip=None):
        best = None
        for st in ((-2, 0.5), (-1, 1), (0, 0.3), (-3, 2)):
            r = minimize(loss, np.array(st, float), args=(skip,), method='Nelder-Mead', options={'maxiter': 3000, 'xatol': 1e-5, 'fatol': 1e-9})
            if best is None or r.fun < best.fun:
                best = r
        return best.x

    th = fit()
    loo = {n: round(abs(float(sig(fit(n)[0] + fit(n)[1] * X[ix]).mean()) - r), 3) for n, (ix, r) in BANDS.items()}
    tha = fit('A_net')
    a_net_loo = round(abs(float(sig(tha[0] + tha[1] * X[A_add]).sum() - sig(tha[0] + tha[1] * X[A_rm]).sum()) - 16.1), 1)
    return th, loo, a_net_loo


report = {'train_items': int(len(y)), 'train_hotspots': int(y.sum()), 'configs': {}}
best = None
hot_groups = sorted({g for g, yy in zip(grp, y) if yy})
for feat in FEATS:
    Ftr = np.load(TR/f'{feat}.npy').astype(np.float32); Fte = np.load(TE/f'{feat}.npy').astype(np.float32)
    sc = StandardScaler().fit(np.concatenate([Ftr, Fte]))
    Atr, Ate = sc.transform(Ftr), sc.transform(Fte)
    for d in DIMS:
        pca = PCA(n_components=d, random_state=0).fit(np.concatenate([Atr, Ate]))
        Ztr, Zte = pca.transform(Atr), pca.transform(Ate)
        s2 = StandardScaler().fit(np.concatenate([Ztr, Zte])); Ztr, Zte = s2.transform(Ztr), s2.transform(Zte)
        for C in CS:
            t0 = time.time()
            gcv = {}
            for g in hot_groups:
                m = LogisticRegression(C=C, max_iter=3000, class_weight='balanced').fit(Ztr[grp != g], y[grp != g])
                if y[grp == g].any() and (~y[grp == g]).any():
                    gcv[g] = round(float(roc_auc_score(y[grp == g], m.predict_proba(Ztr[grp == g])[:, 1])), 3)
            m = LogisticRegression(C=C, max_iter=3000, class_weight='balanced').fit(Ztr, y)
            s = m.predict_proba(Zte)[:, 1]
            means = {n: float(s[ix].mean()) for n, (ix, r) in BANDS.items()}
            rho = float(spearmanr([means[n] for n in BANDS], [r for _, r in BANDS.values()]).correlation)
            th, loo, a_loo = calib(s)
            key = f'{feat}|d{d}|C{C}'
            cfg = {'gcv_auc': gcv, 'gcv_auc_mean': round(float(np.mean(list(gcv.values()))), 3), 'band_mean_score': {n: round(v, 3) for n, v in means.items()},
                   'spearman_vs_measured': round(rho, 3), 'calib_ab': [round(float(v), 3) for v in th], 'loo_abs_err': loo,
                   'max_loo': max(loo.values()), 'A_net_loo_err': a_loo, 'sec': round(time.time() - t0, 1)}
            report['configs'][key] = cfg
            print(json.dumps({key: {k: cfg[k] for k in ('gcv_auc_mean', 'spearman_vs_measured', 'max_loo', 'loo_abs_err', 'A_net_loo_err')}}), flush=True)
            if best is None or (cfg['max_loo'], -rho) < (best[0], best[1]):
                best = (cfg['max_loo'], -rho, key, s, th)

_, _, key, s, th = best
p = sig(th[0] + th[1] * lg(s))
pk = {ki: float(p[pos[ki]]) for ki in te_index}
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
src = lambda ki: next((n for n, ss in srcs if ki in ss), 'other')
f1 = 2 * Sx / (Pn + G)
report['best'] = key
report['from_B'] = {'add': len(add), 'remove': len(rem), 'add_by_source': dict(collections.Counter(src(k) for k in add)),
                    'remove_by_source': dict(collections.Counter(src(k) for k in rem)),
                    'add_rate': round(sum(pk[k] for k in add) / max(len(add), 1), 3), 'remove_rate': round(sum(pk[k] for k in rem) / max(len(rem), 1), 3),
                    'expected_hotspot': round(f1, 4), 'expected_total_gain_over_B': round(0.7 * (f1 - HOTB) / 3, 4)}
if WRITE:
    od = ROOT/'runs/vlm_head_train_r1'
    if od.exists():
        raise SystemExit(f'refusing to overwrite {od}')
    od.mkdir(parents=True)
    oof = collections.defaultdict(dict)
    for (k, i), v in zip(te_index, s):
        oof[k][i] = round(float(v), 6)
    (od/'oof_scores.json').write_text(json.dumps(oof, ensure_ascii=False), encoding='utf-8')
    (od/'batch.json').write_text(json.dumps({'config': key, 'calib_ab': [float(v) for v in th], 'add': sorted([k, i] for k, i in add),
                                             'remove': sorted([k, i] for k, i in rem)}, ensure_ascii=False), encoding='utf-8')
    report['written'] = str(od.relative_to(ROOT))
print(json.dumps({'best': key, 'best_cfg': report['configs'][key], 'from_B': report['from_B'], 'written': report.get('written')}, ensure_ascii=False, indent=1))
