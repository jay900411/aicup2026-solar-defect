# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（GPU 只做偵測推論）。可在前面加一行設定，例如
#   OUT_DIR = 'runs/geometry_v25'; LIMIT = 0
# 測試集 EO 模組框（11/23）：在 geometry_v17 的 ens2flip/hyb（主偵測器 3 個翻轉＋第二偵測器 4 個方向、1280，角點平均後 hyb）上，
#   ms：再加兩個偵測器在 1600、1920 的 4 個方向一起角點平均；
#   ms_glob：ms 之後，邊界貼齊判成外緣（o）的邊改成「黑邊直線往內移 ĉ」，ĉ 依邊方向（左右上下）固定。
#   ĉ 取自 11/23 留出驗證（tmp/v20/eo_combo_remote.py）四個 EO 航次「黑邊−真值邊」的中位數；留出結果：密集 +0.0055、G04 +0.0047。
# 重現檢查：ens2flip/hyb 必須和 runs/geometry_v17b/EO.json 的同名鍵一致（現行 v17_geoEO 的 EO 框）。
# 輸出（不覆寫）：<OUT_DIR>/EO.json＝{影像鍵: {'old': [...], 'ens2flip/hyb': [...], 'ms/hyb': [...], 'ms_glob/hyb': [...]}}，以及 summary.json。
# 物件的數量與順序和 v5c det_eo.json 的 pred 一一對應；只改座標。只讀測試影像與我們自己的預測，不讀任何測試標註。
import collections, json, os, pathlib, sys, time
import cv2
import numpy as np

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/edgesnap-20261112b'))
sys.path.insert(1, str(ROOT/'code_releases/combo-b111890/src'))
import edge_snap as ES  # noqa: E402
from spkit.post.mask_snap import snap_quads, refine_quads  # noqa: E402
from spkit.eval.kit_metric import to_polygon  # noqa: E402

MOD = 'EO'
OUT_DIR = ROOT/globals().get('OUT_DIR', 'runs/geometry_v25'); LIMIT = globals().get('LIMIT', 0)
SECOND = globals().get('SECOND', 'runs/det/eo_foldD_b2/weights/best.pt')
REF_V17B = ROOT/'runs/geometry_v17b/EO.json'
OFF = {'EO': 0.0}
HYB = {'EO': (0.5, 1.0)}
GLOB = globals().get('GLOB', {'U': 0.5785, 'D': -0.395, 'L': 0.938, 'R': 0.0025})
SCALES = globals().get('SCALES', (1600, 1920))
if OUT_DIR.exists():
    raise SystemExit(f'refusing to overwrite {OUT_DIR}')
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))  # noqa: E731
test_root = ROOT/'data/test/9_30_test_set'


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


def frame_edges(q):
    c = q.mean(0); out = []
    for j in range(4):
        a, b = q[j], q[(j + 1) % 4]; d = b - a; L = float(np.hypot(*d))
        u = d / max(L, 1e-9); n = np.array([u[1], -u[0]])
        if np.dot((a + b) / 2 - c, n) < 0:
            n = -n
        out.append((a, b, u, n, L))
    return out


def side_of(n):
    ang = np.degrees(np.arctan2(n[1], n[0]))
    return 'R' if -45 <= ang < 45 else ('D' if 45 <= ang < 135 else ('U' if -135 <= ang < -45 else 'L'))


def intersect(p1, u1, p2, u2):
    cr = u1[0] * u2[1] - u1[1] * u2[0]
    if abs(cr) < 1e-6:
        return None
    t = ((p2[0] - p1[0]) * u2[1] - (p2[1] - p1[1]) * u2[0]) / cr
    return p1 + t * u1


def rebuild(lines, fallback):
    out = []
    for j in range(4):
        (p1, u1), (p2, u2) = lines[(j - 1) % 4], lines[j]
        x = intersect(p1, u1, p2, u2)
        out.append(fallback[j] if x is None or not np.all(np.isfinite(x)) else x)
    return np.array(out)


def apply_glob(img, ref, hyb):
    """與 tmp/v20/eo_combo_remote.py 的 apply_glob 相同；ref＝貼齊前的角點平均框。"""
    if not ref:
        return [], 0
    bnd, binfo = ES.edge_snap(img, [np.asarray(q, np.float64) for q in ref], outer_offset=0.0, outer_weight=1.0, midline_weight=0.0)
    kinds = [bi['edges'] if bi['status'] == 'snapped' else '' for bi in binfo]
    out, moved = [], 0
    for i, h in enumerate(hyb):
        kd = kinds[i] if i < len(kinds) else ''
        if len(kd) != 4 or 'o' not in kd:
            out.append(h); continue
        fh = frame_edges(h); fr = frame_edges(np.asarray(ref[i], np.float64)); fb = frame_edges(np.asarray(bnd[i], np.float64))
        lines = []
        for j in range(4):
            if kd[j] == 'o':
                n = fr[j][3]; sd = side_of(n)
                lines.append((fb[j][0] - GLOB[sd] * n, fb[j][2]))
            else:
                lines.append((fh[j][0], fh[j][2]))
        nq = rebuild(lines, h)
        a0 = abs(cv2.contourArea(h.astype(np.float32))); a1 = abs(cv2.contourArea(nq.astype(np.float32)))
        if a0 > 0 and 0.75 <= a1 / a0 <= 1.3:
            out.append(nq); moved += 1
        else:
            out.append(h)
    return out, moved


OUT_DIR.mkdir(parents=True)
from spkit.yolo_safe import patch_nms_time_limit  # noqa: E402
patch_nms_time_limit()
from ultralytics import YOLO  # noqa: E402
doc = load(ROOT/'runs/submit/v5c/det_eo.json'); meta = doc['meta']
model = YOLO(meta['weights']); model2 = YOLO(str(ROOT/SECOND))
ref17 = load(REF_V17B)
keys = sorted(doc['pred']); keys = keys[:LIMIT] if LIMIT else keys
res = {}; mism = 0; repro_bad = 0; moved_total = 0; n_obj = 0; t0 = time.time()
iou_ms = []; iou_msg = []
for n, k in enumerate(keys):
    img = cv2.imread(str(test_root/k), cv2.IMREAD_COLOR)
    saved = [np.asarray(o['points'], np.float64) for o in doc['pred'][k]]
    inputs = saved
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
        pflips = flipped_views(model, img, meta['conf'])
        sv = flipped_views(model2, img, meta['conf'], include_orig=True)
        e2f, _ = tta_refine(inputs, pflips + sv)
        cur, _ = hyb_snap(img, e2f)
        extra = []
        for s in SCALES:
            extra += flipped_views(model, img, meta['conf'], include_orig=True, imgsz=s)
            extra += flipped_views(model2, img, meta['conf'], include_orig=True, imgsz=s)
        ems, _ = tta_refine(inputs, pflips + sv + extra)
        ms_h, _ = hyb_snap(img, ems)
        msg, moved = apply_glob(img, ems, ms_h)
        moved_total += moved; n_obj += len(saved)
        refq = ref17[k]['ens2flip/hyb']
        if len(refq) != len(cur) or any(np.abs(np.asarray(a) - np.asarray(b)).max() > 1e-6 for a, b in zip(cur, refq)):
            repro_bad += 1
        iou_ms += [quad_iou(a, b) for a, b in zip(cur, ms_h)]
        iou_msg += [quad_iou(a, b) for a, b in zip(cur, msg)]
        out['ens2flip/hyb'] = [np.asarray(q).tolist() for q in cur]
        out['ms/hyb'] = [np.asarray(q).tolist() for q in ms_h]
        out['ms_glob/hyb'] = [np.asarray(q).tolist() for q in msg]
    else:
        out['ens2flip/hyb'] = []; out['ms/hyb'] = []; out['ms_glob/hyb'] = []
    res[k] = out
    if n % 50 == 0:
        print(json.dumps({'n': n, 'k': k, 'sec': round(time.time() - t0)}), flush=True)
(OUT_DIR/'EO.json').write_text(json.dumps(res), encoding='utf-8')
summary = {'images': len(keys), 'objects': n_obj, 'raw_reconstruction_mismatch_images': mism,
           'ens2flip_vs_v17b_mismatch_images': repro_bad, 'glob_moved_objects': moved_total, 'sec': round(time.time() - t0),
           'iou_vs_current_median': {'ms/hyb': round(float(np.median(iou_ms)), 4) if iou_ms else None,
                                     'ms_glob/hyb': round(float(np.median(iou_msg)), 4) if iou_msg else None},
           'iou_vs_current_p10': {'ms/hyb': round(float(np.percentile(iou_ms, 10)), 4) if iou_ms else None,
                                  'ms_glob/hyb': round(float(np.percentile(iou_msg, 10)), 4) if iou_msg else None},
           'glob': GLOB, 'scales': list(SCALES)}
(OUT_DIR/'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
print(json.dumps(summary), flush=True)
