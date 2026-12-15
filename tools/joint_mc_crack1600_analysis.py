# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行（先跑過 tools/joint_mc_variants.py 與 joint_mc_test_scores.py）。
# 推論解析度 1600 時「只有新偵測器判」的裂縫：航段、信心分布、與 1280 結果的關係、同一片模組在連續影格是否一致，以及 VLM／CNN 的同意程度。
# 只用測試影像推論與我們自己的預測，不讀任何標註。
import collections, json, os, pathlib, statistics, sys

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
V = load(ROOT/'runs/research_20261110/joint_mc3_variants.json')['scores']
J = load(ROOT/'runs/research_20261110/joint_mc3_test_scores.json')['scores']
det_eo = load(ROOT/'runs/submit/v5c/det_eo_base.json')['pred']
base = {(k, int(r['obj'])) for k, rows in load(ROOT/'runs/submit/v5c/pdet_eo_base.json').items() if k in det_eo for r in rows if r['p_det'] == 1.0}
cls_eo = load(ROOT/'runs/submit/v5c/cls_eo.json')
vraw = load(ROOT/'runs/vlm_probe/EO_test/pdet_eo_vlm.json')
vlm = {k: {int(r['obj']): r['p_det'] for r in vraw.get(k, [])} for k in det_eo}
cnn = {k: {r['obj']: r['p_cls'][2] for r in cls_eo[k]} for k in det_eo}
seg_of = {}
for sg in load(ROOT/'runs/explore/test_segments.json'):
    for fr in sg['frames']:
        seg_of[fr] = str(sg['seg']) if sg['seg'] < 8 else 'other'
seg = lambda k: seg_of.get(pathlib.Path(k).stem, '?')
s1600 = V['EO_1600']['IoU>=0.5']; s1280ml = V['EO_1280']['IoU>=0.5']
D1600 = {(k, i): v for k in det_eo for i, v in enumerate(s1600[k]) if v >= 0.25}
X1 = {(k, i) for k in det_eo for i, v in enumerate(J['argmax'][k]) if v >= 0.25} - base  # 11/10 登記的 22 個
only = {ki: v for ki, v in D1600.items() if ki not in base}


def bins(vals):
    edges = (0.25, 0.4, 0.5, 0.7, 0.9, 1.01)
    return {f'{a}-{b}': sum(a <= v < b for v in vals) for a, b in zip(edges, edges[1:])}


out = {'det_only_1600': len(only), 'conf_bins': bins(list(only.values())),
       'segments': dict(sorted(collections.Counter(seg(k) for k, _ in only).items())),
       'images': len({k for k, _ in only}),
       'contains_registered_X1': len(set(only) & X1), 'X1_size': len(X1),
       'also_flagged_at_1280_multilabel': sum(s1280ml[k][i] >= 0.25 for k, i in only),
       'vlm_ge_0.5': sum((vlm[k].get(i) or 0) >= 0.5 for k, i in only),
       'vlm_median': round(statistics.median([vlm[k].get(i) or 0 for k, i in only]), 3),
       'cnn_ge_0.5': sum(cnn[k].get(i, 0) >= 0.5 for k, i in only),
       'images_with_multiple_det_only': sum(1 for n in collections.Counter(k for k, _ in only).values() if n > 1),
       'max_det_only_per_image': max(collections.Counter(k for k, _ in only).values()) if only else 0}
for thr in (0.5, 0.7, 0.9):
    sub = {ki for ki, v in only.items() if v >= thr}
    out[f'det_only_conf>={thr}'] = {'n': len(sub), 'segments': dict(sorted(collections.Counter(seg(k) for k, _ in sub).items()))}
s3 = {ki: v for ki, v in only.items() if seg(ki[0]) == '3'}
out['seg3_obj_counts'] = dict(collections.Counter(i for _, i in s3))
both = {ki for ki in D1600 if ki in base}
out['seg3_all_1600_obj19_frames'] = len({k for k, i in D1600 if seg(k) == '3' and i == 19})
out['base_recovered_vs_1280'] = len(both - {(k, i) for k in det_eo for i, v in enumerate(s1280ml[k]) if v >= 0.25})
print(json.dumps(out, ensure_ascii=False, indent=1))
