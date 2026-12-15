# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行（只用 CPU）。可在本檔前面加一行
#   RUNS = ['runs/selftrain_seg0_r2', ...]；多個時把各版分數的 logit 平均（集成）。WRITE_SET = True 時把最佳化後的熱點集合寫到第一個 run 資料夾。
# 段 0 的離線評估器：用公開分數已量到的「帶」命中率（IoU 加權，11/08–11/10），把模型分數校準成「是真熱點的機率」，
#   p(s) = sigmoid(a + b·logit(s))，只用 4 個帶擬合（CNN≥0.05 0.82、VLM 同意的低分帶 0.616、VLM 不同意 0.189、VLM 第 401–800 名 0.092），
#   再預測從沒進過訓練的 v9c（實測 0.26）與 v9d（實測 0.33）檢驗校準準不準。
# 接著以 v11 為底，只動段 0：校準後機率高於損益平衡（目前熱點分項的一半）的加入、低於的拿掉，反覆到穩定，回報預期的熱點分項。
# 只用帶的層級（多個模組的平均），不逐個使用任何標註；也不讀任何標註。
import collections, json, math, os, pathlib, sys
import numpy as np

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
from spkit.ir_band_selection import anchor_threshold, select_band, select_vlm_band

RUNS = globals().get('RUNS') or ['runs/selftrain_seg0_r2']
WRITE_SET = globals().get('WRITE_SET', False)
G, P11, HOT11 = 1215, 1226, 0.55828
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
det_ir_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det_ir = det_ir_doc['pred']
colored = {k: v['colored'] for k, v in det_ir_doc['raw'].items()}
cls_ir = load(ROOT/'runs/submit/v5c/cls_ir.json'); relhot = load(ROOT/'runs/submit/v3/relhot_ir.json')
vlm = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']
v5c = load(ROOT/'runs/submit/v5c/submission.json'); v10 = load(ROOT/'runs/submit/v10/submission.json')
logit = lambda x: math.log(x / (1 - x))
runs = [{k: {int(i): v for i, v in d.items()} for k, d in load(ROOT/r/'oof_scores.json').items()} for r in RUNS]
seg0 = set(runs[0])
score = {(k, i): 1 / (1 + math.exp(-np.mean([logit(min(max(r[k][i], 1e-5), 1 - 1e-5)) for r in runs])))
         for k in seg0 for i in runs[0][k]}

chosen = lambda p: {(k, int(x['obj'])) for k, rows in p.items() for x in rows if x['p_det'] == 1.0}
t = anchor_threshold(det_ir, cls_ir, colored, vlm, quantile=0.2)
top = {cap: chosen(select_vlm_band(det_ir, cls_ir, relhot, colored, vlm, threshold=t, cnn_high=0.001, rel_max=0.5, cap=cap, min_size=100)[0])
       for cap in (400, 800, 1200)}
low = chosen(select_band(det_ir, cls_ir, relhot, colored, cnn_low=0.01, cnn_high=0.05)) | \
    chosen(select_band(det_ir, cls_ir, relhot, colored, cnn_low=0.001, cnn_high=0.01))
dis = {(k, i) for k, i in low if vlm[k][i] < t}
bands_all = {'c05': {(k, i) for k in det_ir for i, o in enumerate(v5c[k]) if o['label'] == 'hotspot' and colored[k]},
             'agree': low - dis, 'dis': dis, 'vlm2': top[800] - top[400],
             'v9c': chosen(select_band(det_ir, cls_ir, relhot, colored, cnn_low=0.0, cnn_high=0.001, rel_min=0.5)), 'v9d': top[400]}
RATE = {'c05': 0.82, 'agree': 0.616, 'dis': 0.189, 'vlm2': 0.092, 'v9c': 0.26, 'v9d': 0.33}
FIT, VAL = ('c05', 'agree', 'dis', 'vlm2'), ('v9c', 'v9d')
bands = {n: [score[ki] for ki in s if ki in score] for n, s in bands_all.items()}
X = {n: np.array([logit(min(max(v, 1e-5), 1 - 1e-5)) for v in xs]) for n, xs in bands.items()}

best = None
for a in np.arange(-8, 4.001, 0.05):
    for b in np.arange(0.05, 3.001, 0.025):
        err = sum(len(X[n]) * (float(np.mean(1 / (1 + np.exp(-(a + b * X[n]))))) - RATE[n]) ** 2 for n in FIT)
        if best is None or err < best[0]:
            best = (err, a, b)
_, A, B = best
cal = lambda s: 1 / (1 + math.exp(-(A + B * logit(min(max(s, 1e-5), 1 - 1e-5)))))
report = {'runs': RUNS, 'calibration': {'a': round(float(A), 3), 'b': round(float(B), 3)},
          'bands': {n: {'n_seg0': len(bands[n]), 'measured': RATE[n], 'predicted': round(float(np.mean([cal(v) for v in bands[n]])), 3),
                        'role': 'fit' if n in FIT else 'validation'} for n in bands}}
report['validation_abs_error'] = {n: round(abs(report['bands'][n]['predicted'] - RATE[n]), 3) for n in VAL}

# 以 v11 為底，只動段 0 的熱點：反覆加入／拿掉，直到沒有任何一片的校準機率跨過損益平衡
v10_hot = {(k, i) for k in det_ir for i, o in enumerate(v10[k]) if o['label'] == 'hotspot'}
H = v10_hot - dis
if len(H) != P11:
    raise SystemExit(f'v11 hotspot set has {len(H)}, expected {P11}')
S, Pn = HOT11 * (P11 + G) / 2, P11
add, rem = set(), set()
for _ in range(20):
    changed = False
    f1 = 2 * S / (Pn + G)
    for ki in sorted((ki for ki in score if ki not in H and ki not in add), key=lambda ki: -cal(score[ki])):
        p = cal(score[ki])
        if p <= f1 / 2:
            break
        add.add(ki); S += p; Pn += 1; f1 = 2 * S / (Pn + G); changed = True
    for ki in sorted((ki for ki in score if ki in H and ki not in rem), key=lambda ki: cal(score[ki])):
        p = cal(score[ki])
        if p >= f1 / 2:
            break
        rem.add(ki); S -= p; Pn -= 1; f1 = 2 * S / (Pn + G); changed = True
    if not changed:
        break
src = lambda ki: next((n for n in ('c05', 'agree', 'dis', 'vlm2', 'v9c', 'v9d') if ki in bands_all[n]), 'other')
f1 = 2 * S / (Pn + G)
report['optimized'] = {'add': len(add), 'remove': len(rem), 'add_by_source': dict(collections.Counter(src(k) for k in add)),
                       'remove_by_source': dict(collections.Counter(src(k) for k in rem)),
                       'expected_hits_added': round(sum(cal(score[k]) for k in add), 1),
                       'expected_hits_removed': round(sum(cal(score[k]) for k in rem), 1),
                       'expected_hotspot': round(f1, 4), 'v11_hotspot': HOT11,
                       'expected_total_gain': round(0.7 * (f1 - HOT11) / 3, 4)}
f129 = ROOT/'runs/selftrain_seg0_r2/file3_candidates.json'
if f129.exists():
    keep = [tuple(x) for x in load(f129)['positions']]
    band3 = top[1200] - top[800]  # 第 3 份實際只取 v9c 與其他：排除 VLM 第 401–1200 名與 VLM 不同意的低分帶
    keep = [(k, int(i)) for k, i in keep if (k, int(i)) not in dis | bands_all['vlm2'] | band3 and (k, int(i)) in score]
    h = sum(cal(score[k]) for k in keep)
    report['registered_file3_estimate'] = {'n_scored': len(keep), 'expected_hit_rate': round(h / max(len(keep), 1), 3)}
if WRITE_SET:
    out = ROOT/RUNS[0]/'optimized_set.json'
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    out.write_text(json.dumps({'runs': RUNS, 'calibration': report['calibration'], 'add': sorted([k, i] for k, i in add),
                               'remove': sorted([k, i] for k, i in rem)}, ensure_ascii=False), encoding='utf-8')
    report['written'] = str(out.relative_to(ROOT))
print(json.dumps(report, ensure_ascii=False, indent=1))
