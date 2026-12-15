# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（GPU 只做偵測推論）。可在前面加一行設定，例如
#   OUT_DIR = 'runs/geometry_v26_ir'; LIMIT = 0
# 測試集 IR 模組框（11/24）：重建 v5c 的 IR 物件（同 geometry_v17；偽彩色影像先經色盤轉灰階），輸出
#   orig/hyb（現行 IR 框，必須和 runs/geometry_v13_raw/IR.json 的 new 一致，當重現檢查）、
#   ens2flip/hyb（主偵測器 3 個翻轉＋第二偵測器 4 個方向、1280，角點平均後 hyb）、
#   ens2flip_ms/hyb（再加兩個偵測器在 1600、1920 的 4 個方向）。不做固定位移（IR 各航次塗黑慣例不同）。
# 輸出（不覆寫）：<OUT_DIR>/IR.json＝{影像鍵: {'old': [...], 'orig/hyb': [...], 'ens2flip/hyb': [...], 'ens2flip_ms/hyb': [...]}}，以及 summary.json。
# 物件的數量與順序和 v5c det_ir.json 的 pred 一一對應；只改座標。只讀測試影像與我們自己的預測，不讀任何測試標註。
import collections, json, os, pathlib, sys, time
import cv2
import numpy as np

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/edgesnap-20261112b'))
sys.path.insert(1, str(ROOT/'code_releases/combo-b111890/src'))
import edge_snap as ES  # noqa: E402
from spkit.post.mask_snap import snap_quads, refine_quads  # noqa: E402
from spkit.data.ironbow import IronbowLUT, is_colored  # noqa: E402
from spkit.eval.kit_metric import to_polygon  # noqa: E402

MOD = 'IR'
OUT_DIR = ROOT/globals().get('OUT_DIR', 'runs/geometry_v26_ir'); LIMIT = globals().get('LIMIT', 0)
SECOND = globals().get('SECOND', 'runs/det/ir_foldD_b2/weights/best.pt')
REF_V13 = ROOT/'runs/geometry_v13_raw/IR.json'
OFF = {'IR': -0.25}
HYB = {'IR': (0.5, 0.5)}
SCALES = globals().get('SCALES', (1600, 1920))
if OUT_DIR.exists():
    raise SystemExit(f'refusing to overwrite {OUT_DIR}')
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))  # noqa: E731
test_root = ROOT/'data/test/9_30_test_set'
lut = IronbowLUT.load(str(ROOT/'data/derived/ironbow_lut.json'))


def small_keep(quads, shape, frac=0.2, border=3):
    """predict_obb.filter_small 的同一規則，但回傳保留的索引（與 geometry_v17 相同）。"""
    if len(quads) < 3 or frac <= 0:
        return list(range(len(quads)))
    h, w = shape[:2]
    areas = [abs(cv2.contourArea(np.asarray(q, np.float32))) for q in quads]
    med = float(np.median(areas)); keep = []
    for i, (q, ar) in enumerate(zip(quads, areas)):
        qq = np.asarray(q, np.float32)
        touches = (qq[:, 0].min() <= border) or (qq[:, 1].min() <= border) or (qq[:, 0].max() >= w - border) or (qq[:, 1].max() >= h - border)
        if ar >= frac * med or touches:
            keep.append(i)
    return keep


def quad_iou(a, b):
    pa, pb = to_polygon(np.asarray(a).tolist()), to_polygon(np.asarray(b).tolist())
    if pa is None or pb is None:
        return 0.0
    inter = pa.intersection(pb).area
    u = pa.area + pb.area - inter
    return inter / u if u > 0 else 0.0


def align_corners(ref, q):
    best, bq = None, q
    for qq in (q, q[::-1]):
        for s in range(4):
            r = np.roll(qq, s, axis=0); d = float(np.sum(np.hypot(*(r - ref).T)))
            if best is None or d < best:
                best, bq = d, r
    return bq


def flipped_views(model, img, conf_thr, include_orig=False, imgsz=1280):
    H, W = img.shape[:2]
    modes = ('', 'h', 'v', 'hv') if include_orig else ('h', 'v', 'hv')
    ims = [img if m == '' else cv2.flip(img, {'h': 1, 'v': 0, 'hv': -1}[m]) for m in modes]
    res = model.predict(source=ims, imgsz=imgsz, conf=0.05, iou=0.6, verbose=False, agnostic_nms=True)
    out = []
    for md, r in zip(modes, res):
        if r.obb is None or len(r.obb) == 0:
            out.append(np.zeros((0, 4, 2))); continue
        q = r.obb.xyxyxyxy.cpu().numpy().astype(np.float64); c = r.obb.conf.cpu().numpy()
        q = q[c >= conf_thr]
        if 'h' in md:
            q[..., 0] = W - q[..., 0]
        if 'v' in md:
            q[..., 1] = H - q[..., 1]
        out.append(q)
    return out


def tta_refine(inputs, views):
    """與 geometry_v17 相同的配對規則；先用外接矩形篩掉不重疊的框（它們的 IoU 必為 0），結果不變、只是變快。"""
    vb = []
    for qv in views:
        if len(qv) == 0:
            vb.append(None); continue
        qv = np.asarray(qv, np.float64)
        vb.append((qv, np.stack([qv[..., 0].min(1), qv[..., 1].min(1), qv[..., 0].max(1), qv[..., 1].max(1)], 1)))
    refined, n_match = [], []
    for q in inputs:
        q = np.asarray(q, np.float64); acc = [q]
        x0, y0, x1, y1 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
        for item in vb:
            if item is None:
                continue
            qv, bb = item
            cand = np.nonzero((bb[:, 0] < x1) & (bb[:, 2] > x0) & (bb[:, 1] < y1) & (bb[:, 3] > y0))[0]
            if len(cand) == 0:
                continue
            ious = [quad_iou(q, qv[j]) for j in cand]
            jj = int(np.argmax(ious))
            if ious[jj] >= 0.5:
                acc.append(align_corners(q, qv[cand[jj]]))
        refined.append(np.mean(acc, axis=0)); n_match.append(len(acc) - 1)
    return refined, n_match


def hyb_snap(img, quads):
    qs = [np.asarray(q, np.float64) for q in quads]
    full, info = ES.edge_snap(img, qs, outer_offset=OFF[MOD], outer_weight=1.0, midline_weight=1.0)
    wo, wm = HYB[MOD]
    part, _ = ES.edge_snap(img, qs, outer_offset=OFF[MOD], outer_weight=wo, midline_weight=wm)
    iso = [inf['edges'] == 'oooo' and inf['status'] == 'snapped' for inf in info]
    return [np.asarray(a if f else b, np.float64) for a, b, f in zip(full, part, iso)], iso


OUT_DIR.mkdir(parents=True)
from spkit.yolo_safe import patch_nms_time_limit  # noqa: E402
patch_nms_time_limit()
from ultralytics import YOLO  # noqa: E402
doc = load(ROOT/'runs/submit/v5c/det_ir.json'); meta = doc['meta']
model = YOLO(meta['weights']); model2 = YOLO(str(ROOT/SECOND))
ref13 = load(REF_V13)
keys = sorted(doc['pred']); keys = keys[:LIMIT] if LIMIT else keys
res = {}; mism = 0; repro_bad = 0; n_obj = 0; t0 = time.time(); n_col = 0
iou_e2 = []; iou_ms = []
for n, k in enumerate(keys):
    img = cv2.imread(str(test_root/k), cv2.IMREAD_COLOR)
    colored = False
    if is_colored(img):
        colored = True; n_col += 1; img = cv2.cvtColor(lut.to_gray(img), cv2.COLOR_GRAY2BGR)
    if colored != bool(doc['raw'][k]['colored']):
        raise SystemExit(f'colored flag mismatch {k}')
    saved = [np.asarray(o['points'], np.float64) for o in doc['pred'][k]]
    inputs = saved
    if not colored:
        rq = np.asarray(doc['raw'][k]['quads'], np.float64).reshape(-1, 4, 2); rc = doc['raw'][k]['conf']
        q0 = [rq[i] for i in range(len(rq)) if rc[i] >= meta['conf']]
        q1 = [q0[i] for i in small_keep(q0, img.shape, meta['small_frac'])]
        sq, src = snap_quads(img, [q.astype(np.float32) for q in q1], use_contour=True)
        if meta['refine'] > 0 and sq:
            sq = refine_quads(img, sq, radius=meta['refine'])
        k2 = small_keep(sq, img.shape, meta['small_frac'])
        final = [np.asarray(sq[i], np.float64) for i in k2]; srcf = [src[i] for i in k2]
        if len(final) != len(saved) or any(np.abs(a - b).max() > 1e-3 for a, b in zip(final, saved)):
            mism += 1; inputs = saved
        else:
            inputs = [q1[s] if s >= 0 else f for s, f in zip(srcf, final)]
    out = {'old': [a.tolist() for a in saved]}
    if saved:
        orig_h, _ = hyb_snap(img, inputs)
        pflips = flipped_views(model, img, meta['conf'])
        sv = flipped_views(model2, img, meta['conf'], include_orig=True)
        e2f, _ = tta_refine(inputs, pflips + sv)
        e2_h, _ = hyb_snap(img, e2f)
        extra = []
        for s_ in SCALES:
            extra += flipped_views(model, img, meta['conf'], include_orig=True, imgsz=s_)
            extra += flipped_views(model2, img, meta['conf'], include_orig=True, imgsz=s_)
        ems, _ = tta_refine(inputs, pflips + sv + extra)
        ms_h, _ = hyb_snap(img, ems)
        n_obj += len(saved)
        refq = ref13[k]['new']
        if len(refq) != len(orig_h) or any(np.abs(np.asarray(a) - np.asarray(b)).max() > 1e-6 for a, b in zip(orig_h, refq)):
            repro_bad += 1
        iou_e2 += [quad_iou(a, b) for a, b in zip(orig_h, e2_h)]
        iou_ms += [quad_iou(a, b) for a, b in zip(orig_h, ms_h)]
        out['orig/hyb'] = [np.asarray(q).tolist() for q in orig_h]
        out['ens2flip/hyb'] = [np.asarray(q).tolist() for q in e2_h]
        out['ens2flip_ms/hyb'] = [np.asarray(q).tolist() for q in ms_h]
    else:
        out['orig/hyb'] = []; out['ens2flip/hyb'] = []; out['ens2flip_ms/hyb'] = []
    res[k] = out
    if n % 50 == 0:
        print(json.dumps({'n': n, 'k': k, 'sec': round(time.time() - t0)}), flush=True)
(OUT_DIR/'IR.json').write_text(json.dumps(res), encoding='utf-8')
summary = {'images': len(keys), 'colored_images': n_col, 'objects': n_obj, 'raw_reconstruction_mismatch_images': mism,
           'orig_vs_v13_mismatch_images': repro_bad, 'sec': round(time.time() - t0),
           'iou_vs_current_median': {'ens2flip/hyb': round(float(np.median(iou_e2)), 4) if iou_e2 else None,
                                     'ens2flip_ms/hyb': round(float(np.median(iou_ms)), 4) if iou_ms else None},
           'iou_vs_current_p10': {'ens2flip/hyb': round(float(np.percentile(iou_e2, 10)), 4) if iou_e2 else None,
                                  'ens2flip_ms/hyb': round(float(np.percentile(iou_ms, 10)), 4) if iou_ms else None},
           'scales': list(SCALES)}
(OUT_DIR/'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
print(json.dumps(summary), flush=True)
