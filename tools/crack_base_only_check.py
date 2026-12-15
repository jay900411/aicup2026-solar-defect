# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行。
# 11/11 第 1 份的候選：v11 的裂縫裡「只有 baseline 標、新偵測器（1280 每框只留最高分類別，≥0.25）不認」的那批。
# 列出數量、所在航段、成因句（深層／表層）分布，並和保留下來的裂縫比較，確認拿掉後兩種成因句都還有，避免文字斷崖。
# 只用測試影像推論與我們自己的預測，不讀任何標註。
import collections, json, os, pathlib, sys

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
det_eo = load(ROOT/'runs/submit/v5c/det_eo_base.json')['pred']
J = load(ROOT/'runs/research_20261110/joint_mc3_test_scores.json')['scores']['argmax']
V = load(ROOT/'runs/research_20261110/joint_mc3_variants.json')['scores']['EO_1600']['IoU>=0.5']
v5c = load(ROOT/'runs/submit/v5c/submission.json')
base = {(k, int(r['obj'])) for k, rows in load(ROOT/'runs/submit/v5c/pdet_eo_base.json').items() if k in det_eo for r in rows if r['p_det'] == 1.0}
cls_eo = load(ROOT/'runs/submit/v5c/cls_eo.json')
cnn = {k: {r['obj']: r['p_cls'][2] for r in cls_eo[k]} for k in det_eo}
seg_of = {}
for sg in load(ROOT/'runs/explore/test_segments.json'):
    for fr in sg['frames']:
        seg_of[fr] = str(sg['seg']) if sg['seg'] < 8 else 'other'
seg = lambda k: seg_of.get(pathlib.Path(k).stem, '?')
existing = {(k, i) for k in det_eo for i, o in enumerate(v5c[k]) if o['label'] == 'crack'}
det1280 = {(k, i) for k in det_eo for i, v in enumerate(J[k]) if v >= 0.25}
det1600 = {(k, i) for k in det_eo for i, v in enumerate(V[k]) if v >= 0.25}
base_only = (existing & base) - det1280
cnn_only = existing - base
reason = lambda S: dict(collections.Counter(v5c[k][i]['reason'][:10] for k, i in S))
kept = (existing - base_only) | (det1280 - existing)  # v11 的裂縫（v5c 的 56 個＋A 的 22 個）拿掉這批之後
out = {'existing_v5c': len(existing), 'baseline_marks': len(existing & base), 'cnn_only': len(cnn_only),
       'base_only_not_det1280': len(base_only), 'base_only_also_not_det1600': len(base_only - det1600),
       'base_only_segments': dict(sorted(collections.Counter(seg(k) for k, _ in base_only).items())),
       'base_only_reasons': reason(base_only), 'base_only_cnn_ge_0.5': sum(cnn[k].get(i, 0) >= 0.5 for k, i in base_only),
       'kept_after_removal': len(kept), 'kept_reasons_from_v5c_objects': reason(kept & existing),
       'cnn_only_reasons': reason(cnn_only), 'cnn_only_in_det1280': len(cnn_only & det1280),
       'base_only_list': sorted(f'{pathlib.Path(k).stem}:{i}' for k, i in base_only)}
print(json.dumps(out, ensure_ascii=False, indent=1))
