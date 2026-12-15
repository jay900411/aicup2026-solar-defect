# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（GPU 推論約一兩分鐘）。依 11/21 08:54 登記。
# 強配方合併偵測器 joint_mc3（0 正常、1 裂縫、2 熱點）在段 0 IR 影格上的「分級」熱點信心：沿用 11/10 joint_mc_test_scores.py 的前處理
# （Ironbow 反查成灰階、輸入 1280、模組框取 v5c det_ir），改成熱點類 multi_label、conf 1e-5、max_det 3000，
# 每個模組取 IoU≥0.5 的熱點框最高信心（不捨入），沒有框記 0。只用測試影像推論，不讀任何標註。
# 輸出：<ROOT>/runs/research_20261121/jmc3_seg0_lowconf.json（已存在就拒絕覆寫）。
import collections, json, os, pathlib, sys, time

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
CODE = ROOT/'code_releases'/'combo-b111890'
sys.path.insert(0, str(CODE/'src'))
os.environ.update(YOLO_CONFIG_DIR=str(ROOT/'cache/yolo'), TEMP=str(ROOT/'cache/tmp'), TMP=str(ROOT/'cache/tmp'))
OUT = ROOT/'runs'/'research_20261121'/'jmc3_seg0_lowconf.json'
OUT.parent.mkdir(parents=True, exist_ok=True)
if OUT.exists():
    raise SystemExit(f'refusing to overwrite {OUT}')
from shapely.strtree import STRtree
from spkit.yolo_safe import patch_nms_time_limit
patch_nms_time_limit()
from ultralytics.utils import nms as N
_inner = N.non_max_suppression
STATE = {'forced': 0}


def _multi(*args, **kw):
    kw['multi_label'] = True; STATE['forced'] += 1
    return _inner(*args, **kw)


N.non_max_suppression = _multi
from ultralytics import YOLO
from spkit.predict_obb import load_image_for_model
from spkit.data.ironbow import IronbowLUT
from spkit.eval.kit_metric import to_polygon

load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))  # noqa: E731
test_root = ROOT/'data/test/9_30_test_set'
lut = IronbowLUT.load(str(ROOT/'data/derived/ironbow_lut.json'))
model = YOLO(str(ROOT/'runs/det/joint_mc3/weights/best.pt'))
det = load(ROOT/'runs/submit/v5c/det_ir.json')['pred']
seg0 = set()
for sg in load(ROOT/'runs/explore/test_segments.json'):
    if sg['seg'] == 0:
        seg0 |= set(sg['frames'])
keys = sorted(k for k in det if pathlib.Path(k).stem in seg0)
print('seg0 IR frames', len(keys), flush=True)
out = {}; nbox = 0; t0 = time.time()
for s in range(0, len(keys), 8):
    chunk = keys[s:s + 8]
    imgs = [load_image_for_model(str(test_root/k), lut) for k in chunk]
    res = model.predict(source=imgs, imgsz=1280, conf=1e-5, iou=0.6, classes=[2], max_det=3000, verbose=False)
    for j, k in enumerate(chunk):
        r = res[j]
        boxes = [] if r.obb is None or len(r.obb) == 0 else list(zip(r.obb.xyxyxyxy.cpu().numpy(), r.obb.conf.cpu().numpy()))
        nbox += len(boxes)
        valid = [(to_polygon(q.tolist()), float(c)) for q, c in boxes]
        valid = [(pg, c) for pg, c in valid if pg is not None and pg.area > 0]
        tree = STRtree([pg for pg, _ in valid]) if valid else None
        row = []
        for o in det[k]:
            pm = to_polygon(o['points']); best = 0.0
            if pm is not None and tree is not None:
                for idx in tree.query(pm):
                    pb, c = valid[int(idx)]
                    inter = pm.intersection(pb).area
                    iou = inter / (pm.area + pb.area - inter) if inter > 0 else 0.0
                    if iou >= 0.5 and c > best:
                        best = c
            row.append(float(f'{best:.8g}'))
        out[k] = row
if STATE['forced'] == 0:
    raise RuntimeError('multi_label switch never reached NMS')
OUT.write_text(json.dumps({'conf': 1e-5, 'frames': len(out), 'boxes': nbox, 'scores': out}), encoding='utf-8')
nz = sum(1 for v in out.values() for x in v if x > 0)
print('done', round(time.time() - t0, 1), 's | boxes', nbox, '| modules', sum(len(v) for v in out.values()), '| nonzero', nz, flush=True)
