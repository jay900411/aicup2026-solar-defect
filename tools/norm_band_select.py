# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（只用 CPU）。前面可加一行設定，例如
#   K = 100; WRITE = True; OUT = 'runs/research_20261112/norm_band100.json'
# 量測帶：norm=image 小模型（runs/cls/ir_rect_noctx_norm_all 第 8 輪，只用訓練集標註訓練、沒用任何偽標籤）在段 0
# 「從沒量過的區域」挑分數最高的 K 個，作為加到 B 上的一帶。從沒量過＝不在 B 的熱點、也不在任何公開量過的集合
#（CNN≥0.05、VLM 同意／不同意帶、VLM 前 400 與第 401–800 名、v9c、11/11 的 129 個、A 加入的 100 個、B 拿掉的 105 個、
# 物理量的 210 個）。目的：量這一族模型在以前所有模型外推失敗的區域（物理量 0.20、VLM 0.33）的命中率。
# 只用測試影像推論與我們自己的預測，不讀任何標註。
import collections, json, os, pathlib, sys
import numpy as np

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
from spkit.ir_band_selection import anchor_threshold, select_band, select_vlm_band  # noqa: E402

K = globals().get('K', 100); WRITE = globals().get('WRITE', False)
SCORE_FILE = globals().get('SCORE_FILE', '')  # 另一份排序依據：{影像鍵: {物件序: logit}}（例如種子集成）；預設用第 8 輪單模型
COMPARE = globals().get('COMPARE', '')  # 已寫出的帶（{add: [...]}），回報和這次挑出的重疊
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
seg0 = set(load(ROOT/'runs/selftrain_seg0_r2/summary.json')['fold_of_frame'])
SCORE_KIND = globals().get('SCORE_KIND', 'logit')  # SCORE_FILE 的值是 logit 或機率（例如自我訓練的 oof_scores.json）
if SCORE_FILE:
    norm = {(k, int(i)): (float(1 / (1 + np.exp(-v))) if SCORE_KIND == 'logit' else float(v))
            for k, d in load(ROOT/SCORE_FILE).items() if k in seg0 for i, v in d.items()}
else:
    norm = {(k, int(o['obj'])): o['p_cls'][1] for k, rows in load(ROOT/'runs/research_20261112/cls_ir_norm_ep8.json').items() if k in seg0 for o in rows}
det_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det = det_doc['pred']
colored = {k: v['colored'] for k, v in det_doc['raw'].items()}
cls = load(ROOT/'runs/submit/v5c/cls_ir.json'); rel_doc = load(ROOT/'runs/submit/v3/relhot_ir.json')
vlm = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']
v5c = load(ROOT/'runs/submit/v5c/submission.json'); v10 = load(ROOT/'runs/submit/v10/submission.json')
cnn = {k: {int(o['obj']): o['p_cls'][1] for o in v} for k, v in cls.items()}
rel = {k: {int(o['obj']): o['p_rel'] for o in v} for k, v in rel_doc.items()}
chosen = lambda p: {(k, int(x['obj'])) for k, rows in p.items() for x in rows if x['p_det'] == 1.0}
t = anchor_threshold(det, cls, colored, vlm, quantile=0.2)
top = {cap: chosen(select_vlm_band(det, cls, rel_doc, colored, vlm, threshold=t, cnn_high=0.001, rel_max=0.5, cap=cap, min_size=100)[0])
       for cap in (400, 800)}
low = chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.01, cnn_high=0.05)) | \
    chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.001, cnn_high=0.01))
dis = {(k, i) for k, i in low if vlm[k][i] < t}
vlm2, v9d = top[800] - top[400], top[400]
v9c = chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.0, cnn_high=0.001, rel_min=0.5))
st = {(k, int(i)) for k, i in load(ROOT/'runs/selftrain_seg0_r2/file3_candidates.json')['positions']}
nb = load(ROOT/'runs/selftrain_seg0_r2/next_batch.json')
rem321 = {(k, int(i)) for k, i in nb['remove']}; add100 = {(k, int(i)) for k, i in nb['add']}
c210 = {(k, int(i)) for k, i in load(ROOT/'runs/featmodel_seg0_r1/c_batch_final.json')['add']}
c05 = {(k, i) for k in det for i, o in enumerate(v5c[k]) if o['label'] == 'hotspot' and colored[k]}
measured = c05 | low | vlm2 | v9d | v9c | st | add100 | rem321 | c210
v10_hot = {(k, i) for k in det for i, o in enumerate(v10[k]) if o['label'] == 'hotspot'}
st129 = st - dis - vlm2 - (chosen(select_vlm_band(det, cls, rel_doc, colored, vlm, threshold=t, cnn_high=0.001, rel_max=0.5, cap=1200, min_size=100)[0]) - top[800])
H = ((v10_hot - dis) | st129 | add100) - rem321
pool = [ki for ki in norm if ki not in measured and ki not in H]
pool.sort(key=lambda ki: -norm[ki])
band = pool[:K]
arr = lambda f: np.array([f(k, i) for k, i in band])
q = lambda a: [round(float(np.percentile(a, p)), 4) for p in (0, 25, 50, 75, 100)]
lg = lambda x: float(np.log(max(x, 1e-6) / max(1 - x, 1e-6)))
rep = {'seg0_modules': len(norm), 'measured': len(measured & set(norm)), 'B_seg0_hot': len(H & set(norm)), 'pool': len(pool), 'K': len(band),
       'norm_p_quartiles': q(arr(lambda k, i: norm[(k, i)])), 'pool_rank_K_threshold_p': float(norm[band[-1]]) if band else None,
       'old_cnn_quartiles': q(arr(lambda k, i: cnn[k][i])), 'vlm_quartiles': q(arr(lambda k, i: vlm[k][i])),
       'relhot_quartiles': q(arr(lambda k, i: rel[k][i])), 'frames': len({k for k, _ in band}),
       'max_per_frame': max(collections.Counter(k for k, _ in band).values()) if band else 0,
       'measured_bands_norm_p_median': {n: round(float(np.median([norm[x] for x in s if x in norm])), 4) for n, s in
                                        (('c05', c05), ('agree', low - dis), ('dis', dis), ('v9d', v9d), ('v9c', v9c), ('c210', c210))}}
if COMPARE:
    prev = {(k, int(i)) for k, i in load(ROOT/COMPARE)['add']}
    rep['overlap_with_compare'] = len(prev & set(band))
if WRITE:
    out = ROOT/globals()['OUT']
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    out.write_text(json.dumps({'source': 'cls_ir_norm_ep8 top-K in never-measured seg-0 region', 'add': sorted([k, i] for k, i in band), 'remove': []},
                              ensure_ascii=False), encoding='utf-8')
    rep['written'] = str(out.relative_to(ROOT))
print(json.dumps(rep, ensure_ascii=False, indent=1))
