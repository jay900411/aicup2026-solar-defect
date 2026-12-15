# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（GPU 只做偵測推論）。前面加設定，例如
#   MODS = ('IR',); WEIGHTS = {'IR': 'runs/det/ir_foldA_hr1920/weights/best.pt'}; IMGSZ = {'IR': 1920}; OUT_DIR = 'runs/geometry_hr1920'; LIMIT = 0
# 測試集模組框換成另一個偵測器的框（11/20，1920 解析度訓練的偵測器）：
#   物件集合、數量、順序沿用 v5c det_*.json 的 pred（不增不減）；每個物件找新偵測器單次偵測裡 IoU 最高、且 ≥0.5 的框，
#   套和現行相同的混合貼齊（edge_snap，IR 外緣 0.5／中線 0.5、EO 0.5／1.0；孤立模組完全貼齊）；配不到的物件保留現行框。
#   這和留出評估（偵測器單次＋hyb）是同一個做法。
# 輸出（不覆寫）：<OUT_DIR>/{IR,EO}.json＝{影像鍵: {'old': v5c 框, 'new': 新框, 'matched': 每個物件有沒有配到新偵測}}，以及 summary.json。
#   組檔時只換 matched 的物件（配不到的保留底版現行框，因為現行框已經過其他幾何步驟，不等於 v5c 的 old）。
# 只讀測試影像與我們自己的預測，不讀任何測試標註。
import collections, json, os, pathlib, sys, time
import cv2
import numpy as np

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/edgesnap-20261112b'))
sys.path.insert(1, str(ROOT/'code_releases/combo-b111890/src'))
import edge_snap as ES  # noqa: E402
from spkit.data.ironbow import IronbowLUT, is_colored  # noqa: E402
from spkit.eval.kit_metric import to_polygon  # noqa: E402

MODS = globals().get('MODS', ('IR',))
WEIGHTS = globals()['WEIGHTS']
IMGSZ = globals().get('IMGSZ', {})
OUT_DIR = ROOT/globals().get('OUT_DIR', 'runs/geometry_hr1920'); LIMIT = globals().get('LIMIT', 0)
OFF = {'IR': -0.25, 'EO': 0.0}
HYB = {'IR': (0.5, 0.5), 'EO': (0.5, 1.0)}
test_root = ROOT/'data/test/9_30_test_set'
lut = IronbowLUT.load(str(ROOT/'data/derived/ironbow_lut.json'))


def load(p):
    return json.loads(pathlib.Path(p).read_text(encoding='utf-8'))


def quad_iou(a, b):
    pa, pb = to_polygon(a), to_polygon(b)
    if not (pa.is_valid and pb.is_valid):
        return 0.0
    inter = pa.intersection(pb).area
    return inter / max(pa.area + pb.area - inter, 1e-9)


def align_corners(ref, q):
    best, bq = None, q
    for qq in (q, q[::-1]):
        for s in range(4):
            r = np.roll(qq, s, axis=0); d = float(np.sum(np.hypot(*(r - ref).T)))
            if best is None or d < best:
                best, bq = d, r
    return bq


if OUT_DIR.exists():
    raise SystemExit(f'refusing to overwrite {OUT_DIR}')
OUT_DIR.mkdir(parents=True)
from spkit.yolo_safe import patch_nms_time_limit  # noqa: E402
patch_nms_time_limit()
from ultralytics import YOLO  # noqa: E402
summary = {}
for mod in MODS:
    doc = load(ROOT/f'runs/submit/v5c/det_{mod.lower()}.json'); meta = doc['meta']
    model = YOLO(str(ROOT/WEIGHTS[mod])); imgsz = IMGSZ.get(mod, 1280)
    keys = sorted(doc['pred']); keys = keys[:LIMIT] if LIMIT else keys
    res = {}; st = collections.Counter(); ious_new_vs_old = []; t0 = time.time()
    for k in keys:
        img = cv2.imread(str(test_root/k), cv2.IMREAD_COLOR)
        colored = False
        if mod == 'IR' and is_colored(img):
            colored = True; img = cv2.cvtColor(lut.to_gray(img), cv2.COLOR_GRAY2BGR)
        if colored != bool(doc['raw'][k]['colored']):
            raise SystemExit(f'colored flag mismatch {k}')
        saved = [np.asarray(o['points'], np.float64) for o in doc['pred'][k]]
        out = {'old': [a.tolist() for a in saved], 'new': [a.tolist() for a in saved], 'matched': [False] * len(saved)}
        if saved:
            r = model.predict(source=[img], imgsz=imgsz, conf=0.05, iou=0.6, verbose=False, agnostic_nms=True)[0]
            det = []
            if r.obb is not None and len(r.obb):
                q = r.obb.xyxyxyxy.cpu().numpy().astype(np.float64); c = r.obb.conf.cpu().numpy()
                det = [q[i] for i in range(len(q)) if c[i] >= meta['conf']]
            picked, has = [], []
            for s in saved:
                cand = [(quad_iou(s, d), j) for j, d in enumerate(det)]
                best = max(cand) if cand else (0.0, -1)
                if best[0] >= 0.5:
                    picked.append(align_corners(s, det[best[1]])); has.append(True)
                else:
                    picked.append(s); has.append(False)
            wo, wm = HYB[mod]
            full, info = ES.edge_snap(img, picked, outer_offset=OFF[mod], outer_weight=1.0, midline_weight=1.0)
            part, _ = ES.edge_snap(img, picked, outer_offset=OFF[mod], outer_weight=wo, midline_weight=wm)
            iso = [inf['edges'] == 'oooo' and inf['status'] == 'snapped' for inf in info]
            new = []
            for i, s in enumerate(saved):
                if not has[i]:
                    new.append(s); st['unmatched_keep_old'] += 1; continue
                q = np.asarray(full[i] if iso[i] else part[i], np.float64)
                new.append(q); st['matched'] += 1; st['isolated'] += int(iso[i])
                ious_new_vs_old.append(quad_iou(s, q))
            st['extra_new_detections'] += max(0, len(det) - sum(has))
            out['new'] = [np.asarray(q, np.float64).tolist() for q in new]; out['matched'] = [bool(h) for h in has]
        res[k] = out
    (OUT_DIR/f'{mod}.json').write_text(json.dumps(res), encoding='utf-8')
    summary[mod] = {'images': len(keys), 'weights': WEIGHTS[mod], 'imgsz': imgsz, **st,
                    'iou_new_vs_saved_median': round(float(np.median(ious_new_vs_old)), 4) if ious_new_vs_old else None,
                    'sec': round(time.time() - t0)}
    print(json.dumps({mod: summary[mod]}), flush=True)
(OUT_DIR/'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
