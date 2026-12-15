# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（GPU 推論約數分鐘）。
# 強配方合併偵測器的「細節沒調好」檢查：同一組權重，比較幾種推論設定下的熱點與裂縫候選數，以及和其他模型的同意程度。
#   IR：A 反轉灰階@1280（11/10 原設定）、B 原色@1280、C 反轉灰階@1600、D 原色@1600；EO：@1280、@1600。
#   每種都同時算模組配對門檻 IoU≥0.5 與 ≥0.3，並統計每個框和模組的最佳 IoU 分布。
# 只用測試影像推論與我們自己的預測，不讀任何標註。分數寫到 <ROOT>/runs/research_20261110/joint_mc3_variants.json。
import collections, json, os, pathlib, sys, time

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases'/'combo-b111890'/'src'))
os.environ.update(YOLO_CONFIG_DIR=str(ROOT/'cache/yolo'), TEMP=str(ROOT/'cache/tmp'), TMP=str(ROOT/'cache/tmp'))
OUT = ROOT/'runs'/'research_20261110'/'joint_mc3_variants.json'
if OUT.exists():
    raise SystemExit(f'refusing to overwrite {OUT}')
import cv2
from shapely.strtree import STRtree
from spkit.yolo_safe import patch_nms_time_limit
patch_nms_time_limit()
from ultralytics.utils import nms as N
_inner = N.non_max_suppression
N.non_max_suppression = lambda *a, **kw: _inner(*a, **{**kw, 'multi_label': True})  # 每類各自保留
from ultralytics import YOLO
from spkit.predict_obb import load_image_for_model
from spkit.data.ironbow import IronbowLUT
from spkit.eval.kit_metric import to_polygon

load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
test_root = ROOT/'data/test/9_30_test_set'
lut = IronbowLUT.load(str(ROOT/'data/derived/ironbow_lut.json'))
model = YOLO(str(ROOT/'runs/det/joint_mc3/weights/best.pt'))
det = {'EO': load(ROOT/'runs/submit/v5c/det_eo_base.json')['pred'], 'IR': load(ROOT/'runs/submit/v5c/det_ir.json')['pred']}
colored = {k: v['colored'] for k, v in load(ROOT/'runs/submit/v5c/det_ir.json')['raw'].items()}
v10 = load(ROOT/'runs/submit/v10/submission.json')
v10_hot = {(k, i) for k in det['IR'] for i, o in enumerate(v10[k]) if o['label'] == 'hotspot'}
vlm = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']
vlm_yes = {(k, i) for k in det['IR'] for i, v in enumerate(vlm[k]) if v >= 0.562176525592804}
base_eo = {(k, int(r['obj'])) for k, rows in load(ROOT/'runs/submit/v5c/pdet_eo_base.json').items() if k in det['EO'] for r in rows if r['p_det'] == 1.0}


def raw_color(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def run(mod, cls, imgsz, color):
    keys = sorted(det[mod]); s5, s3 = {}, {}; ious = collections.Counter(); nb = 0
    for s in range(0, len(keys), 8):
        chunk = keys[s:s + 8]
        imgs = [raw_color(test_root/k) if (color and mod == 'IR' and colored[k]) else
                load_image_for_model(str(test_root/k), lut if mod == 'IR' else None) for k in chunk]
        for k, r in zip(chunk, model.predict(source=imgs, imgsz=imgsz, conf=0.01, iou=0.6, classes=[cls], max_det=1000, verbose=False)):
            boxes = [] if r.obb is None or len(r.obb) == 0 else list(zip(r.obb.xyxyxyxy.cpu().numpy(), r.obb.conf.cpu().numpy()))
            mods = [to_polygon(o['points']) for o in det[mod][k]]
            valid = [(to_polygon(q.tolist()), float(c)) for q, c in boxes]
            valid = [(p, c) for p, c in valid if p is not None and p.area > 0]
            nb += len(valid)
            r5 = [0.0] * len(mods); r3 = [0.0] * len(mods)
            tree = STRtree([pm if pm is not None else to_polygon([[0, 0], [0, 0], [0, 0], [0, 0]]) for pm in mods]) if mods else None
            for pb, c in valid:
                best = 0.0
                if tree is not None:
                    for idx in tree.query(pb):
                        pm = mods[int(idx)]
                        if pm is None or not pm.intersects(pb):
                            continue
                        inter = pm.intersection(pb).area; iou = inter / (pm.area + pb.area - inter)
                        best = max(best, iou)
                        if iou >= 0.5: r5[int(idx)] = max(r5[int(idx)], c)
                        if iou >= 0.3: r3[int(idx)] = max(r3[int(idx)], c)
                if c >= 0.05:
                    ious['>=0.5' if best >= 0.5 else '0.3-0.5' if best >= 0.3 else '0.1-0.3' if best >= 0.1 else '<0.1'] += 1
            s5[k] = r5; s3[k] = r3
    return {'IoU>=0.5': s5, 'IoU>=0.3': s3}, dict(ious), nb


summary = {}; store = {}; t0 = time.time()
for name, imgsz, color in (('IR_A_gray1280', 1280, False), ('IR_B_color1280', 1280, True), ('IR_C_gray1600', 1600, False), ('IR_D_color1600', 1600, True)):
    sc, ious, nb = run('IR', 2, imgsz, color); store[name] = sc
    for match, s in sc.items():
        f = {(k, i) for k in s for i, v in enumerate(s[k]) if v >= 0.05}
        fc = {ki for ki in f if colored[ki[0]]}
        summary[f'{name}|{match}'] = {'flags@0.05': len(f), 'colored': len(fc), 'gray': len(f) - len(fc),
                                      'colored_new_vs_v10': len(fc - v10_hot), 'colored_new_and_vlm': len((fc - v10_hot) & vlm_yes),
                                      'agree_v10': len(f & v10_hot), 'agree_vlm': len(f & vlm_yes)}
    summary[f'{name}|box_best_iou@conf0.05'] = ious; summary[f'{name}|boxes@0.01'] = nb
for name, imgsz in (('EO_1280', 1280), ('EO_1600', 1600)):
    sc, ious, nb = run('EO', 1, imgsz, False); store[name] = sc
    for match, s in sc.items():
        f = {(k, i) for k in s for i, v in enumerate(s[k]) if v >= 0.25}
        summary[f'{name}|{match}'] = {'crack@0.25': len(f), 'and_baseline': len(f & base_eo), 'det_only': len(f - base_eo), 'base_only': len(base_eo - f)}
    summary[f'{name}|box_best_iou@conf0.05'] = ious
summary['seconds'] = round(time.time() - t0, 1)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({'scores': store, 'summary': summary}, ensure_ascii=False), encoding='utf-8')
print(json.dumps(summary, ensure_ascii=False, indent=1))
