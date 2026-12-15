# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（GPU 推論約數分鐘）。
# 強配方合併偵測器（joint_mc3：0 正常、1 裂縫、2 熱點）在測試集上的異常分數，並和其他模型比重疊。只用測試影像推論，不讀任何標註。
# EO 取裂縫類、IR 取熱點類；IR 和 v5c 一樣先以 Ironbow 查表把偽彩色反轉成灰階。
# 「每框只留最高分類別」（argmax）與「每類各自保留」（multi_label）兩種都算。
# 對到我們的模組框（IoU≥0.5）給每片模組一個分數；對不到任何模組（IoU<0.3）的框另外記錄。
# 輸出：<ROOT>/runs/research_20261110/joint_mc3_test_scores.json；摘要印到 stdout。
import collections, json, os, pathlib, sys, time

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
CODE = ROOT/'code_releases'/'combo-b111890'
sys.path.insert(0, str(CODE/'src'))
os.environ.update(YOLO_CONFIG_DIR=str(ROOT/'cache/yolo'), TEMP=str(ROOT/'cache/tmp'), TMP=str(ROOT/'cache/tmp'))
OUT = ROOT/'runs'/'research_20261110'/'joint_mc3_test_scores.json'
if OUT.exists():
    raise SystemExit(f'refusing to overwrite {OUT}')
from shapely.strtree import STRtree
from spkit.yolo_safe import patch_nms_time_limit
patch_nms_time_limit()
from ultralytics.utils import nms as N
_inner = N.non_max_suppression
STATE = {'multi_label': False, 'calls': 0, 'forced': 0}


def _switch(*args, **kw):
    STATE['calls'] += 1
    if STATE['multi_label']:
        kw['multi_label'] = True; STATE['forced'] += 1
    return _inner(*args, **kw)


N.non_max_suppression = _switch
from ultralytics import YOLO
from spkit.predict_obb import load_image_for_model
from spkit.data.ironbow import IronbowLUT
from spkit.eval.kit_metric import to_polygon

load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
test_root = ROOT/'data/test/9_30_test_set'
lut = IronbowLUT.load(str(ROOT/'data/derived/ironbow_lut.json'))
weights = ROOT/'runs/det/joint_mc3/weights/best.pt'
model = YOLO(str(weights))
v5c = load(ROOT/'runs/submit/v5c/submission.json')
v10 = load(ROOT/'runs/submit/v10/submission.json')
det = {'EO': load(ROOT/'runs/submit/v5c/det_eo_base.json')['pred'], 'IR': load(ROOT/'runs/submit/v5c/det_ir.json')['pred']}
colored = {k: v['colored'] for k, v in load(ROOT/'runs/submit/v5c/det_ir.json')['raw'].items()}
base = {'EO': load(ROOT/'runs/submit/v5c/pdet_eo_base.json'), 'IR': load(ROOT/'runs/submit/v5/pdet_ir_base.json')}
vlm = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']
VLM_T = 0.562176525592804
seg_of = {}
for sg in load(ROOT/'runs/explore/test_segments.json'):
    for fr in sg['frames']:
        seg_of[fr] = str(sg['seg']) if sg['seg'] < 8 else 'other'
CLASS = {'EO': 1, 'IR': 2}
scores = {m: {} for m in ('argmax', 'multi_label')}
unmatched = {}
t0 = time.time(); nboxes = collections.Counter()
for mod in ('EO', 'IR'):
    keys = sorted(det[mod])
    for s in range(0, len(keys), 8):
        chunk = keys[s:s + 8]
        imgs = [load_image_for_model(str(test_root/k), lut if mod == 'IR' else None) for k in chunk]
        res = {}
        for mode in ('argmax', 'multi_label'):
            STATE['multi_label'] = mode == 'multi_label'
            res[mode] = model.predict(source=imgs, imgsz=1280, conf=0.01, iou=0.6, classes=[CLASS[mod]], max_det=1000, verbose=False)
        STATE['multi_label'] = False
        for j, k in enumerate(chunk):
            mods = [to_polygon(o['points']) for o in det[mod][k]]
            for mode in ('argmax', 'multi_label'):
                r = res[mode][j]
                boxes = [] if r.obb is None or len(r.obb) == 0 else list(zip(r.obb.xyxyxyxy.cpu().numpy(), r.obb.conf.cpu().numpy()))
                nboxes[f'{mod}/{mode}'] += len(boxes)
                valid = [(pg, float(c), q) for (q, c), pg in zip(boxes, [to_polygon(q.tolist()) for q, _ in boxes]) if pg is not None and pg.area > 0]
                tree = STRtree([pg for pg, _, _ in valid]) if valid else None
                best_of_box = [0.0] * len(valid)
                row = []
                for pm in mods:
                    best = 0.0
                    if pm is not None and tree is not None:
                        for idx in tree.query(pm):
                            pb, c, _ = valid[int(idx)]
                            inter = pm.intersection(pb).area
                            iou = inter / (pm.area + pb.area - inter) if inter > 0 else 0.0
                            best_of_box[int(idx)] = max(best_of_box[int(idx)], iou)
                            if iou >= 0.5 and c > best:
                                best = c
                    row.append(round(best, 5))
                scores[mode][k] = row
                if mode == 'multi_label':
                    lone = [[[round(float(x), 1) for x in q.reshape(-1)], round(c, 5)] for (pg, c, q), b in zip(valid, best_of_box) if b < 0.3]
                    if lone:
                        unmatched[k] = lone
if STATE['forced'] == 0:
    raise RuntimeError('multi_label switch never reached NMS')
TH = (0.01, 0.05, 0.1, 0.25, 0.5)


def flags(mode, mod, t):
    return {(k, i) for k in det[mod] for i, v in enumerate(scores[mode][k]) if v >= t}


ref = {'EO': {(k, i) for k in det['EO'] for i, o in enumerate(v5c[k]) if o['label'] == 'crack'},
       'IR_v5c': {(k, i) for k in det['IR'] for i, o in enumerate(v5c[k]) if o['label'] == 'hotspot'},
       'IR_v10': {(k, i) for k in det['IR'] for i, o in enumerate(v10[k]) if o['label'] == 'hotspot'}}
based = {m: {(k, int(r['obj'])) for k, rows in base[m].items() if k in det[m] for r in rows if r['p_det'] == 1.0} for m in ('EO', 'IR')}
vlm_yes = {(k, i) for k in det['IR'] for i, v in enumerate(vlm[k]) if v >= VLM_T}
summary = {'seconds': round(time.time() - t0, 1), 'boxes': dict(nboxes), 'nms_calls': STATE['calls'], 'forced': STATE['forced'],
           'unmatched_box_images': len(unmatched), 'unmatched_boxes': sum(map(len, unmatched.values())),
           'reference_sizes': {'EO_v5c_crack': len(ref['EO']), 'EO_baseline_marked': len(based['EO']), 'IR_v5c_hot': len(ref['IR_v5c']),
                               'IR_v10_hot': len(ref['IR_v10']), 'IR_baseline_marked': len(based['IR']), 'IR_vlm_yes': len(vlm_yes)}}
for mode in ('argmax', 'multi_label'):
    for t in TH:
        e = flags(mode, 'EO', t); h = flags(mode, 'IR', t)
        hc = {ki for ki in h if colored[ki[0]]}
        seg = collections.Counter(seg_of.get(pathlib.Path(k).stem, '?') for k, _ in e)
        summary[f'{mode}@{t}'] = {
            'EO_crack': len(e), 'EO_and_v5c_crack': len(e & ref['EO']), 'EO_and_baseline': len(e & based['EO']), 'EO_by_segment': dict(sorted(seg.items())),
            'IR_hot': len(h), 'IR_hot_colored': len(hc), 'IR_hot_gray': len(h) - len(hc),
            'IR_and_v5c': len(h & ref['IR_v5c']), 'IR_and_v10': len(h & ref['IR_v10']), 'IR_and_baseline': len(h & based['IR']),
            'IR_and_vlm': len(h & vlm_yes), 'IR_colored_new_vs_v10': len(hc - ref['IR_v10']),
            'IR_colored_new_vs_v10_and_vlm': len((hc - ref['IR_v10']) & vlm_yes)}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({'weights': str(weights.relative_to(ROOT)), 'scores': scores, 'unmatched_boxes': unmatched, 'summary': summary,
                           'note': 'test-image inference only; EO class 1 crack, IR class 2 hotspot (Ironbow inverse); module match IoU>=0.5'},
                          ensure_ascii=False), encoding='utf-8')
print(json.dumps(summary, ensure_ascii=False, indent=1))
