# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行（只用 CPU）。可在本檔前面加一行 RUN_DIR = 'runs/selftrain_seg0_r2'、
#   WRITE = True（把選出的新增／拿掉清單寫到 RUN_DIR/next_batch.json，不覆寫）。
# 段 0 離線評估器第二版（11/11）：第一版系統性低估「訓練時沒見過的群」約 0.12–0.14，這版加一個偏移量 c：
#   p = sigmoid(a + b·logit(s) + c·u)，u＝1 表示這片模組在該版自我訓練中沒有任何偽標籤。
#   先用 4 個見過的群擬合 a、b：CNN≥0.05 0.82、VLM 同意的低分帶 0.616、VLM 不同意 0.189、VLM 第 401–800 名 0.092；
#   再用 3 個沒見過的群擬合 c：v9c 0.26、v9d 0.33、自我訓練新增的 129 個 0.445（11/11 公開結果）。
#   檢驗：留一法，每次拿掉一個沒見過的群，用另外兩群擬合 c，再預測被拿掉的那群。
# 接著以 v12 為底（只動段 0），校準後機率高於損益平衡的加入、低於的拿掉，反覆到穩定，回報預期的熱點分項。
# 只用帶的層級（多個模組的平均）的公開量測，不逐個使用任何標註；也不讀任何標註。
import collections, json, math, os, pathlib, sys
import numpy as np

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
from spkit.ir_band_selection import anchor_threshold, select_band, select_vlm_band

RUNS = globals().get('RUNS') or [globals().get('RUN_DIR') or 'runs/selftrain_seg0_r2']  # 多個時把各版分數的 logit 平均（集成）
RUN = ROOT/RUNS[0]
WRITE = globals().get('WRITE', False)
G, P12, HOT12 = 1215, 1262, 0.58216  # v12：v11 拿掉 93 個灰階、加入 129 個；熱點分項由 11/11 兩份實測合併推得
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
det_ir_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det_ir = det_ir_doc['pred']
colored = {k: v['colored'] for k, v in det_ir_doc['raw'].items()}
cls_ir = load(ROOT/'runs/submit/v5c/cls_ir.json'); relhot = load(ROOT/'runs/submit/v3/relhot_ir.json')
vlm = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']
v5c = load(ROOT/'runs/submit/v5c/submission.json'); v10 = load(ROOT/'runs/submit/v10/submission.json')
cnn = {k: {int(o['obj']): o['p_cls'][1] for o in v} for k, v in cls_ir.items()}
rel = {k: {int(o['obj']): o['p_rel'] for o in v} for k, v in relhot.items()}
lg = lambda x: math.log(min(max(x, 1e-5), 1 - 1e-5) / (1 - min(max(x, 1e-5), 1 - 1e-5)))
runs = [{k: {int(i): v for i, v in d.items()} for k, d in load(ROOT/r/'oof_scores.json').items()} for r in RUNS]
oof = {k: {i: 1 / (1 + math.exp(-float(np.mean([lg(r[k][i]) for r in runs])))) for i in runs[0][k]} for k in runs[0]}
seg0 = set(oof); items = [(k, i) for k in seg0 for i in oof[k]]

chosen = lambda p: {(k, int(x['obj'])) for k, rows in p.items() for x in rows if x['p_det'] == 1.0}
t = anchor_threshold(det_ir, cls_ir, colored, vlm, quantile=0.2)
top = {cap: chosen(select_vlm_band(det_ir, cls_ir, relhot, colored, vlm, threshold=t, cnn_high=0.001, rel_max=0.5, cap=cap, min_size=100)[0])
       for cap in (400, 800, 1200)}
low = chosen(select_band(det_ir, cls_ir, relhot, colored, cnn_low=0.01, cnn_high=0.05)) | \
    chosen(select_band(det_ir, cls_ir, relhot, colored, cnn_low=0.001, cnn_high=0.01))
dis = {(k, i) for k, i in low if vlm[k][i] < t}
vlm2, band3 = top[800] - top[400], top[1200] - top[800]
v9c = chosen(select_band(det_ir, cls_ir, relhot, colored, cnn_low=0.0, cnn_high=0.001, rel_min=0.5))
cand = load(ROOT/'runs/selftrain_seg0_r2/file3_candidates.json')
st129 = {(k, int(i)) for k, i in cand['positions']} - dis - vlm2 - band3
if len(st129) != 129:
    raise SystemExit(f'st129 reconstruction gives {len(st129)}')
bands_all = {'c05': {(k, i) for k in det_ir for i, o in enumerate(v5c[k]) if o['label'] == 'hotspot' and colored[k]},
             'agree': low - dis, 'dis': dis, 'vlm2': vlm2, 'v9c': v9c, 'v9d': top[400], 'st129': st129}
RATE = {'c05': 0.82, 'agree': 0.616, 'dis': 0.189, 'vlm2': 0.092, 'v9c': 0.26, 'v9d': 0.33, 'st129': 0.445}
SEEN, UNSEEN = ('c05', 'agree', 'dis', 'vlm2'), ('v9c', 'v9d', 'st129')


def labelled(ki):  # 第二版自我訓練有沒有給這片模組偽標籤（正樣本、困難負樣本或簡單負樣本）
    k, i = ki; c, v, r = cnn[k][i], vlm[k][i], rel[k][i]
    return c >= 0.05 or (0.001 <= c < 0.05 and v >= t) or ki in dis or ki in vlm2 or (c < 0.001 and v < 0.3 and r < 0.5)


U = {ki: 0.0 if labelled(ki) else 1.0 for ki in items}
X = {ki: lg(oof[ki[0]][ki[1]]) for ki in items}
mem = {n: [ki for ki in s if ki in X] for n, s in bands_all.items()}
sig = lambda z: 1 / (1 + np.exp(-z))


def band_mean(n, a, b, c):
    z = np.array([a + b * X[ki] + c * U[ki] for ki in mem[n]])
    return float(np.mean(sig(z)))


best = None
for a in np.arange(-8, 4.001, 0.05):
    for b in np.arange(0.05, 6.001, 0.05):  # 上限 6：物理量模型的分數偏保守，斜率在 3 時頂到上限
        err = sum(len(mem[n]) * (band_mean(n, a, b, 0.0) - RATE[n]) ** 2 for n in SEEN if all(U[ki] == 0 for ki in mem[n]))
        if best is None or err < best[0]:
            best = (err, a, b)
_, A, B = best


def fit_c(names):
    grid = np.arange(-2, 4.001, 0.01)
    errs = [sum(len(mem[n]) * (band_mean(n, A, B, c) - RATE[n]) ** 2 for n in names) for c in grid]
    return float(grid[int(np.argmin(errs))])


C = fit_c(UNSEEN)
loo = {}
for n in UNSEEN:
    c_n = fit_c([m for m in UNSEEN if m != n])
    loo[n] = {'c_without': round(c_n, 2), 'predicted': round(band_mean(n, A, B, c_n), 3), 'measured': RATE[n],
              'abs_error': round(abs(band_mean(n, A, B, c_n) - RATE[n]), 3)}
report = {'runs': RUNS, 'a': round(float(A), 3), 'b': round(float(B), 3), 'c': round(C, 2),
          'seen_check': {n: {'predicted': round(band_mean(n, A, B, C), 3), 'measured': RATE[n], 'u_frac': round(float(np.mean([U[k] for k in mem[n]])), 2)} for n in SEEN},
          'leave_one_out': loo, 'max_loo_error': max(v['abs_error'] for v in loo.values())}
p = {ki: float(sig(A + B * X[ki] + C * U[ki])) for ki in items}

v10_hot = {(k, i) for k in det_ir for i, o in enumerate(v10[k]) if o['label'] == 'hotspot'}
H = {ki for ki in (v10_hot - dis) | st129 if ki in p}  # v12 在段 0 的熱點（灰階 93 個不在段 0）
S, Pn = HOT12 * (P12 + G) / 2, P12
START_FROM = globals().get('START_FROM', 'v12')  # 'A'：從 11/12 的 A 出發（v12 拿掉 v9d 216、加入 100；預估熱點 0.6375）
ADD_ONLY = globals().get('ADD_ONLY', False)       # True：只挑要加入的，不拿掉
if START_FROM == 'A':
    nb = load(ROOT/'runs/selftrain_seg0_r2/next_batch.json')
    rem_v9d = {(k, int(i)) for k, i in nb['remove']} & top[400]
    add_a = {(k, int(i)) for k, i in nb['add']}
    if (len(rem_v9d), len(add_a)) != (216, 100):
        raise SystemExit(f'A reconstruction mismatch {len(rem_v9d)}/{len(add_a)}')
    H = (H - rem_v9d) | add_a
    Pn = P12 - 216 + 100; S = 0.6375 * (Pn + G) / 2
add, rem = set(), set()
for _ in range(20):
    changed = False; f1 = 2 * S / (Pn + G)
    for ki in sorted((ki for ki in p if ki not in H and ki not in add), key=lambda ki: -p[ki]):
        if p[ki] <= f1 / 2:
            break
        add.add(ki); S += p[ki]; Pn += 1; f1 = 2 * S / (Pn + G); changed = True
    for ki in sorted((ki for ki in H if ki not in rem), key=lambda ki: p[ki]):
        if ADD_ONLY or p[ki] >= f1 / 2:
            break
        rem.add(ki); S -= p[ki]; Pn -= 1; f1 = 2 * S / (Pn + G); changed = True
    if not changed:
        break
src = lambda ki: next((n for n in ('c05', 'agree', 'st129', 'dis', 'vlm2', 'v9c', 'v9d') if ki in bands_all[n]), 'band3' if ki in band3 else 'other')
f1 = 2 * S / (Pn + G)
report['optimized_from_v12'] = {
    'add': len(add), 'remove': len(rem), 'add_by_source': dict(collections.Counter(src(k) for k in add)),
    'remove_by_source': dict(collections.Counter(src(k) for k in rem)),
    'add_expected_rate': round(sum(p[k] for k in add) / max(len(add), 1), 3), 'remove_expected_rate': round(sum(p[k] for k in rem) / max(len(rem), 1), 3),
    'expected_hotspot': round(f1, 4), 'start_from': START_FROM, 'start_hotspot': round(2 * (HOT12 * (P12 + G) / 2 if START_FROM == 'v12' else 0.6375 * (P12 - 116 + G) / 2) / ((P12 if START_FROM == 'v12' else P12 - 116) + G), 4),
    'expected_total_gain_over_start': round(0.7 * (f1 - (HOT12 if START_FROM == 'v12' else 0.6375)) / 3, 4)}
if WRITE:
    out = RUN/(globals().get('OUT_NAME') or 'next_batch.json')
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    out.write_text(json.dumps({'calibration': {'a': A, 'b': B, 'c': C}, 'add': sorted([k, i] for k, i in add),
                               'remove': sorted([k, i] for k, i in rem), 'p': {f'{k}|{i}': round(p[(k, i)], 4) for k, i in add | rem}},
                              ensure_ascii=False), encoding='utf-8')
    report['written'] = str(out.relative_to(ROOT))
print(json.dumps(report, ensure_ascii=False, indent=1))
