# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行（先跑過 tools/joint_mc_test_scores.py）。
# 裂縫三群（新偵測器∩baseline、只有新偵測器、只有 baseline）各自的航段分布，以及 VLM 零樣本與 EO CNN 的同意程度；
# 對不到模組的偵測框；新偵測器對 v5c 灰階熱點的同意程度與成因。只用我們自己的預測與測試影像推論的分數，不讀任何標註。
import collections, json, os, pathlib, statistics, sys

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
J = load(ROOT/'runs/research_20261110/joint_mc3_test_scores.json')
det_eo = load(ROOT/'runs/submit/v5c/det_eo_base.json')['pred']
det_ir_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det_ir = det_ir_doc['pred']
colored = {k: v['colored'] for k, v in det_ir_doc['raw'].items()}
v5c = load(ROOT/'runs/submit/v5c/submission.json')
cls_eo = load(ROOT/'runs/submit/v5c/cls_eo.json'); cls_ir = load(ROOT/'runs/submit/v5c/cls_ir.json')
base_eo = load(ROOT/'runs/submit/v5c/pdet_eo_base.json')
vlm_eo_raw = load(ROOT/'runs/vlm_probe/EO_test/pdet_eo_vlm.json')
seg_of = {}
for sg in load(ROOT/'runs/explore/test_segments.json'):
    for fr in sg['frames']:
        seg_of[fr] = str(sg['seg']) if sg['seg'] < 8 else 'other'
seg = lambda k: seg_of.get(pathlib.Path(k).stem, '?')
out = {}
# VLM 零樣本分數對齊（必須逐張逐物件對上）
vlm_eo, mismatch = {}, 0
for k, objs in det_eo.items():
    rows = {int(r['obj']): r['p_det'] for r in vlm_eo_raw.get(k, [])}
    if set(rows) != set(range(len(objs))):
        mismatch += 1
    vlm_eo[k] = [rows.get(i) for i in range(len(objs))]
out['vlm_eo_alignment_mismatched_images'] = mismatch
cnn_crack = {k: [r['p_cls'][2] for r in sorted(cls_eo[k], key=lambda r: r['obj'])] for k in det_eo}
sc = J['scores']
D = {(k, i) for k in det_eo for i, v in enumerate(sc['argmax'][k]) if v >= 0.25}
D_ml = {(k, i) for k in det_eo for i, v in enumerate(sc['multi_label'][k]) if v >= 0.05}
B = {(k, int(r['obj'])) for k, rows in base_eo.items() if k in det_eo for r in rows if r['p_det'] == 1.0}
C = {(k, i) for k in det_eo for i, o in enumerate(v5c[k]) if o['label'] == 'crack'}


def describe(name, s):
    v = [vlm_eo[k][i] for k, i in s if vlm_eo[k][i] is not None]
    c = [cnn_crack[k][i] for k, i in s]
    return {'n': len(s), 'segments': dict(sorted(collections.Counter(seg(k) for k, _ in s).items())),
            'images': len({k for k, _ in s}),
            'vlm_median': round(statistics.median(v), 3) if v else None, 'vlm_ge_0.5': sum(x >= 0.5 for x in v),
            'vlm_ge_0.9': sum(x >= 0.9 for x in v), 'cnn_median': round(statistics.median(c), 4) if c else None,
            'cnn_ge_0.5': sum(x >= 0.5 for x in c), 'in_v5c': len(s & C)}


out['crack'] = {'det_and_base': describe('det_and_base', D & B), 'det_only': describe('det_only', D - B),
                'base_only': describe('base_only', B - D), 'ml_extra_over_argmax': describe('ml_extra', D_ml - D),
                'v5c_cnn_only': describe('v5c_cnn_only', C - B)}
all_v = [x for k in det_eo for x in vlm_eo[k] if x is not None]
out['vlm_eo_all_modules'] = {'n': len(all_v), 'ge_0.5': sum(x >= 0.5 for x in all_v), 'ge_0.9': sum(x >= 0.9 for x in all_v)}
um = J['unmatched_boxes']
out['unmatched'] = {'EO_images': sorted({seg(k) for k in um if '/EO/' in k}), 'IR_images': sorted({seg(k) for k in um if '/IR/' in k}),
                    'EO_boxes': sum(len(v) for k, v in um.items() if '/EO/' in k), 'IR_boxes': sum(len(v) for k, v in um.items() if '/IR/' in k),
                    'EO_conf': sorted(round(c, 3) for k, v in um.items() if '/EO/' in k for _, c in v)[-10:],
                    'IR_conf': sorted(round(c, 3) for k, v in um.items() if '/IR/' in k for _, c in v)[-10:]}
gray_hot = {(k, i) for k in det_ir if not colored[k] for i, o in enumerate(v5c[k]) if o['label'] == 'hotspot'}
H = {(k, i) for k in det_ir for i, v in enumerate(sc['multi_label'][k]) if v >= 0.05}
reason = lambda k, i: v5c[k][i].get('reason', '')[:12]
out['gray_hot'] = {'v5c_gray_hotspots': len(gray_hot), 'detector_agrees': len(gray_hot & H),
                   'reasons_all': dict(collections.Counter(reason(k, i) for k, i in gray_hot)),
                   'reasons_agreed': dict(collections.Counter(reason(k, i) for k, i in gray_hot & H)),
                   'cnn_ge_0.5_all': sum(next(r for r in cls_ir[k] if r['obj'] == i)['p_cls'][1] >= 0.5 for k, i in gray_hot),
                   'detector_flags_gray_total': len({ki for ki in H if not colored[ki[0]]})}
print(json.dumps(out, ensure_ascii=False, indent=1))
