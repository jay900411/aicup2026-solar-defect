# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（GPU 只做翻轉後的偵測推論）。前面加一行設定，例如
#   MODS = ('IR', 'EO'); OUT_DIR = 'runs/geometry_v17'; LIMIT = 0
# 測試集模組框的候選幾何（11/16）：重建 v5c 的後處理（同 tools/geometry_v13.py 的 MODE='raw'），對每個物件的原始偵測框
#   orig：直接用；tta：再加上水平、垂直、雙向翻轉後的偵測（同一個偵測器、對回原座標、IoU≥0.5 的最佳配對），角點平均；
# 再套貼齊做法：hyb（現行混合）、full（四邊完全貼齊）、o1m05（孤立完全貼齊；其餘外緣全、中線半）。
# 輸出鍵：orig/hyb（必須和 runs/geometry_v13_raw 的 new 一致，當重現檢查）、orig/full、tta/hyb、tta/full、tta/o1m05。
# 輸出（不覆寫）：<OUT_DIR>/{IR,EO}.json＝{影像鍵: {'old': [...], '<輸入>/<做法>': [...]}}，以及 summary.json。
# 物件的數量與順序和 v5c det_*.json 的 pred 一一對應；只改座標。只讀測試影像與我們自己的預測，不讀任何測試標註。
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

MODS = globals().get('MODS', ('IR', 'EO'))
OUT_DIR = ROOT/globals().get('OUT_DIR', 'runs/geometry_v17'); LIMIT = globals().get('LIMIT', 0)
# 可選的第二偵測器（另一個訓練集、同樣沒看過測試航次），例如 {'IR': 'runs/det/ir_foldD_b2/weights/best.pt', 'EO': ...}；預設不用。
# 有設定時多輸出 ens2/hyb（主＋第二各單次）、ens2flip/hyb（主＋第二各 4 個翻轉方向）。
SECOND = globals().get('SECOND', {})
REF_V13 = ROOT/'runs/geometry_v13_raw'
OFF = {'IR': -0.25, 'EO': 0.0}
HYB = {'IR': (0.5, 0.5), 'EO': (0.5, 1.0)}
KEYS = ('orig/hyb', 'orig/full', 'tta/hyb', 'tta/full', 'tta/o1m05')
if OUT_DIR.exists():
    raise SystemExit(f'refusing to overwrite {OUT_DIR}')
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))  # noqa: E731
lut = IronbowLUT.load(str(ROOT/'data/derived/ironbow_lut.json'))
test_root = ROOT/'data/test/9_30_test_set'
seg0 = {pathlib.Path(x).stem for x in load(ROOT/'runs/selftrain_seg0_r2/summary.json')['fold_of_frame']}


def small_keep(quads, shape, frac=0.2, border=3):
    """predict_obb.filter_small 的同一規則，但回傳保留的索引。"""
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


def flipped_views(model, img, conf_thr, include_orig=False):
    H, W = img.shape[:2]
    modes = ('', 'h', 'v', 'hv') if include_orig else ('h', 'v', 'hv')
    ims = [img if m == '' else cv2.flip(img, {'h': 1, 'v': 0, 'hv': -1}[m]) for m in modes]
    res = model.predict(source=ims, imgsz=1280, conf=0.05, iou=0.6, verbose=False, agnostic_nms=True)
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
    refined, n_match = [], []
    for q in inputs:
        q = np.asarray(q, np.float64); acc = [q]
        for qv in views:
            if len(qv) == 0:
                continue
            ious = [quad_iou(q, x) for x in qv]
            j = int(np.argmax(ious))
            if ious[j] >= 0.5:
                acc.append(align_corners(q, qv[j]))
        refined.append(np.mean(acc, axis=0)); n_match.append(len(acc) - 1)
    return refined, n_match


def snaps(img, quads, mod):
    qs = [np.asarray(q, np.float64) for q in quads]
    full, info = ES.edge_snap(img, qs, outer_offset=OFF[mod], outer_weight=1.0, midline_weight=1.0)
    wo, wm = HYB[mod]
    part, _ = ES.edge_snap(img, qs, outer_offset=OFF[mod], outer_weight=wo, midline_weight=wm)
    o1m05, _ = ES.edge_snap(img, qs, outer_offset=OFF[mod], outer_weight=1.0, midline_weight=0.5)
    iso = [inf['edges'] == 'oooo' and inf['status'] == 'snapped' for inf in info]
    pick = lambda alt: [a if f else b for a, b, f in zip(full, alt, iso)]  # noqa: E731
    return {'hyb': pick(part), 'full': full, 'o1m05': pick(o1m05)}, iso


OUT_DIR.mkdir(parents=True)
from spkit.yolo_safe import patch_nms_time_limit  # noqa: E402
patch_nms_time_limit()
from ultralytics import YOLO  # noqa: E402
summary = {}
for mod in MODS:
    doc = load(ROOT/f'runs/submit/v5c/det_{mod.lower()}.json'); meta = doc['meta']
    model = YOLO(meta['weights'])
    model2 = YOLO(str(ROOT/SECOND[mod])) if mod in SECOND else None
    keys_mod = KEYS + (('ens2/hyb', 'ens2flip/hyb') if model2 is not None else ())
    ref = load(REF_V13/f'{mod}.json')
    keys = sorted(doc['pred']); keys = keys[:LIMIT] if LIMIT else keys
    res, stats = {}, collections.defaultdict(lambda: collections.defaultdict(list))
    mism = 0; repro_bad = 0; t0 = time.time()
    for k in keys:
        img = cv2.imread(str(test_root/k), cv2.IMREAD_COLOR)
        colored = False
        if mod == 'IR' and is_colored(img):
            colored = True; img = cv2.cvtColor(lut.to_gray(img), cv2.COLOR_GRAY2BGR)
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
            o, iso = snaps(img, inputs, mod)
            pflips = flipped_views(model, img, meta['conf'])
            t_in, n_match = tta_refine(inputs, pflips)
            t, _ = snaps(img, t_in, mod)
            cand = {'orig/hyb': o['hyb'], 'orig/full': o['full'], 'tta/hyb': t['hyb'], 'tta/full': t['full'], 'tta/o1m05': t['o1m05']}
            if model2 is not None:
                sv = flipped_views(model2, img, meta['conf'], include_orig=True)
                e2, n2 = tta_refine(inputs, [sv[0]])
                e2f, _ = tta_refine(inputs, pflips + sv)
                cand['ens2/hyb'] = snaps(img, e2, mod)[0]['hyb']; cand['ens2flip/hyb'] = snaps(img, e2f, mod)[0]['hyb']
                stats_second = n2
            else:
                stats_second = []
            refq = ref[k]['new']
            if len(refq) != len(saved) or any(np.abs(np.asarray(a) - np.asarray(b)).max() > 1e-6 for a, b in zip(cand['orig/hyb'], refq)):
                repro_bad += 1
            part = 'seg0' if (mod == 'IR' and pathlib.Path(k).stem in seg0) else ('pseudocolor_other' if colored else ('gray' if mod == 'IR' else 'EO'))
            for kk in keys_mod:
                out[kk] = [np.asarray(q, np.float64).tolist() for q in cand[kk]]
                stats[part][kk] += [quad_iou(a, b) for a, b in zip(cand['orig/hyb'], cand[kk])]
            stats[part]['tta_matches'] += n_match
            stats[part]['second_matches'] += stats_second
            stats[part]['iso'] += [int(f) for f in iso]
        else:
            for kk in keys_mod:
                out[kk] = []
        res[k] = out
    (OUT_DIR/f'{mod}.json').write_text(json.dumps(res), encoding='utf-8')
    summary[mod] = {'images': len(keys), 'raw_reconstruction_mismatch_images': mism, 'orig_hyb_vs_v13_mismatch_images': repro_bad,
                    'sec': round(time.time() - t0),
                    'by_part': {p: {'n': len(v['iso']), 'isolated': int(sum(v['iso'])),
                                    'tta_matches_mean': round(float(np.mean(v['tta_matches'])), 3) if v['tta_matches'] else None,
                                    'second_match_rate': round(float(np.mean(v['second_matches'])), 3) if v['second_matches'] else None,
                                    'iou_vs_current_median': {kk: round(float(np.median(v[kk])), 4) for kk in keys_mod if v[kk]}}
                                for p, v in stats.items()}}
    print(json.dumps({mod: summary[mod]}), flush=True)
(OUT_DIR/'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
