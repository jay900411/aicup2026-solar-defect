# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行（只用 CPU）。在本檔前面加一行設定，例如
#   RUNS = ['runs/selftrain_seg0_r6']; EXTRA_NEG = 'runs/selftrain_seg0_r6_extra_neg.json'; ADD_ONLY = False; WRITE = True; OUT_NAME = 'v13_batch.json'
# 段 0 離線評估器第三版（11/12）：
#   p = sigmoid(a + b·logit(s) + c·u)，u＝1 表示這片模組在該模型的訓練中沒有偽標籤（EXTRA_NEG 給的集合也算有標籤）。
#   校準點（帶層級的公開量測，限段 0 的模組）：
#     CNN≥0.05 0.82、VLM 同意的低分帶 0.616、VLM 不同意 0.189、VLM 第 401–800 名 0.092、v9c 0.26、v9d 0.33、
#     11/11 的 129 個 0.445、11/12 B 拿掉的 105 個 0.180、11/12 物理量新增的 210 個 0.200，
#     以及約束「A 加入的 100 個命中 − A 拿掉的 v9d 216 個命中 ≈ +16.1」。
#   a、b、c 對全部校準點一起擬合（Nelder-Mead，多個起點）；每個點都做留一檢驗。
#   以 B（實測熱點 0.63665、P＝1,041）為底，只動段 0：校準機率高於損益平衡的加入、低於的拿掉，反覆到穩定。
# 只用帶層級的公開量測與我們自己的預測，不逐個使用任何標註；也不讀任何標註。
import collections, json, math, os, pathlib, sys
import numpy as np
from scipy.optimize import minimize

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
from spkit.ir_band_selection import anchor_threshold, select_band, select_vlm_band

RUNS = globals().get('RUNS') or ['runs/selftrain_seg0_r2', 'runs/selftrain_seg0_r3', 'runs/selftrain_seg0_r4']
EXTRA_NEG = globals().get('EXTRA_NEG', '')
ADD_ONLY = globals().get('ADD_ONLY', False); REMOVE_ONLY = globals().get('REMOVE_ONLY', False)
WRITE = globals().get('WRITE', False)
G, PB, HOTB = 1215, 1041, 0.63665
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
det_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det = det_doc['pred']
colored = {k: v['colored'] for k, v in det_doc['raw'].items()}
cls = load(ROOT/'runs/submit/v5c/cls_ir.json'); rel_doc = load(ROOT/'runs/submit/v3/relhot_ir.json')
vlm = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']
v5c = load(ROOT/'runs/submit/v5c/submission.json'); v10 = load(ROOT/'runs/submit/v10/submission.json')
cnn = {k: {int(o['obj']): o['p_cls'][1] for o in v} for k, v in cls.items()}
rel = {k: {int(o['obj']): o['p_rel'] for o in v} for k, v in rel_doc.items()}
lg = lambda x: math.log(min(max(x, 1e-5), 1 - 1e-5) / (1 - min(max(x, 1e-5), 1 - 1e-5)))
runs = [{k: {int(i): v for i, v in d.items()} for k, d in load(ROOT/r/'oof_scores.json').items()} for r in RUNS]
items = [(k, i) for k in runs[0] for i in runs[0][k]]
X = {ki: float(np.mean([lg(r[ki[0]][ki[1]]) for r in runs])) for ki in items}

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
extra = {(k, int(i)) for k, i in load(ROOT/EXTRA_NEG)['positions']} if EXTRA_NEG else set()


def labelled(ki):
    k, i = ki; c, v, r = cnn[k][i], vlm[k][i], rel[k][i]
    return c >= 0.05 or (0.001 <= c < 0.05 and v >= t) or ki in dis or ki in vlm2 or ki in extra or (c < 0.001 and v < 0.3 and r < 0.5)


U = {ki: 0.0 if labelled(ki) else 1.0 for ki in items}
BANDS = {'c05': (c05, 0.82), 'agree': (low - dis, 0.616), 'dis': (dis, 0.189), 'vlm2': (vlm2, 0.092), 'v9c': (v9c, 0.26),
         'v9d': (v9d, 0.33), 'st129': (st129, 0.445), 'rm105': (rm105, 0.180), 'c210': (c210, 0.200)}
mem = {n: np.array([[X[ki], U[ki]] for ki in s if ki in X]) for n, (s, _) in BANDS.items()}
A_add = np.array([[X[ki], U[ki]] for ki in add100 if ki in X]); A_rm = np.array([[X[ki], U[ki]] for ki in rm216 if ki in X])
sig = lambda z: 1 / (1 + np.exp(-z))
prob = lambda m, th: sig(th[0] + th[1] * m[:, 0] + th[2] * m[:, 1])


def loss(th, skip=None):
    e = 0.0
    for n, (_, r) in BANDS.items():
        if n != skip and len(mem[n]):
            e += len(mem[n]) * (float(prob(mem[n], th).mean()) - r) ** 2
    if skip != 'A_net':
        e += ((float(prob(A_add, th).sum() - prob(A_rm, th).sum()) - 16.1) ** 2) / 100.0  # 以命中數計的約束，除以 100 換成和帶相近的尺度
    return e


def fit(skip=None):
    best = None
    for start in ((-2, 0.5, 1), (-1, 1, 0), (-3, 0.3, 2), (0, 2, 0), (-2, 1.5, -1)):
        r = minimize(loss, np.array(start, float), args=(skip,), method='Nelder-Mead', options={'maxiter': 4000, 'xatol': 1e-4, 'fatol': 1e-8})
        if best is None or r.fun < best.fun:
            best = r
    return best.x


th = fit()
report = {'runs': RUNS, 'extra_neg': EXTRA_NEG, 'theta': [round(float(v), 3) for v in th],
          'fit': {n: [round(float(prob(mem[n], th).mean()), 3), r] for n, (_, r) in BANDS.items()},
          'A_net_pred': round(float(prob(A_add, th).sum() - prob(A_rm, th).sum()), 1)}
loo = {}
for n, (_, r) in BANDS.items():
    th_n = fit(skip=n)
    loo[n] = round(abs(float(prob(mem[n], th_n).mean()) - r), 3)
th_a = fit(skip='A_net')
loo['A_net(hits)'] = round(abs(float(prob(A_add, th_a).sum() - prob(A_rm, th_a).sum()) - 16.1), 1)
report['leave_one_out_abs_error'] = loo
report['max_loo_band_error'] = max(v for k, v in loo.items() if k != 'A_net(hits)')

p = {ki: float(sig(th[0] + th[1] * X[ki] + th[2] * U[ki])) for ki in items}
v10_hot = {(k, i) for k in det for i, o in enumerate(v10[k]) if o['label'] == 'hotspot'}
H = {ki for ki in ((v10_hot - dis) | st129 | add100) - rem321 if ki in p}  # B 在段 0 的熱點
S, Pn = HOTB * (PB + G) / 2, PB
add, rem = set(), set()
for _ in range(20):
    changed = False; f1 = 2 * S / (Pn + G)
    if not REMOVE_ONLY:
        for ki in sorted((ki for ki in p if ki not in H and ki not in add), key=lambda ki: -p[ki]):
            if p[ki] <= f1 / 2:
                break
            add.add(ki); S += p[ki]; Pn += 1; f1 = 2 * S / (Pn + G); changed = True
    if not ADD_ONLY:
        for ki in sorted((ki for ki in H if ki not in rem), key=lambda ki: p[ki]):
            if p[ki] >= f1 / 2:
                break
            rem.add(ki); S -= p[ki]; Pn -= 1; f1 = 2 * S / (Pn + G); changed = True
    if not changed:
        break
srcs = (('c05', c05), ('agree', low - dis), ('st129', st129), ('add100', add100), ('dis', dis), ('vlm2', vlm2), ('band3', band3),
        ('v9c', v9c), ('v9d', v9d), ('c210', c210))
src = lambda ki: next((n for n, s in srcs if ki in s), 'other')
f1 = 2 * S / (Pn + G)
report['from_B'] = {'add': len(add), 'remove': len(rem), 'add_by_source': dict(collections.Counter(src(k) for k in add)),
                    'remove_by_source': dict(collections.Counter(src(k) for k in rem)),
                    'add_rate': round(sum(p[k] for k in add) / max(len(add), 1), 3), 'remove_rate': round(sum(p[k] for k in rem) / max(len(rem), 1), 3),
                    'expected_hotspot': round(f1, 4), 'B_hotspot': HOTB, 'expected_total_gain_over_B': round(0.7 * (f1 - HOTB) / 3, 4)}
if WRITE:
    out = ROOT/RUNS[0]/(globals().get('OUT_NAME') or 'v13_batch.json')
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    out.write_text(json.dumps({'theta': [float(v) for v in th], 'add': sorted([k, i] for k, i in add), 'remove': sorted([k, i] for k, i in rem)},
                              ensure_ascii=False), encoding='utf-8')
    report['written'] = str(out.relative_to(ROOT))
print(json.dumps(report, ensure_ascii=False, indent=1))
