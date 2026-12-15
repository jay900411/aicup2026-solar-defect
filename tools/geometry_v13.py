# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（只用 CPU）。前面加一行設定，例如
#   MODE = 'raw'; MODS = ('IR', 'EO'); OUT_DIR = 'runs/geometry_v13'; LIMIT = 0
# 對 v5c 的測試集模組框套用「混合逐邊貼齊」，輸出和 v5c det_*.json 的 pred（也就是 B 的物件）逐位置一一對應的新框。
#   混合：孤立模組（四邊都朝外且貼齊成功）完全貼齊；其他（密集陣列）IR 外緣與內部邊各移一半、EO 外緣移一半內部取中線。
#   MODE='raw'：重建 v5c 的後處理（信心 ≥ meta.conf → 小框過濾 → 灰階 IR／EO 用 snap_quads（IR 再精修）→ 小框過濾），
#              逐框核對與存檔的 pred 完全相同後，以「原始偵測框」為輸入；snap_quads 新補的框（沒有對應原始框）用現有的框。
#   MODE='current'：直接以存檔的 pred 為輸入。
#   偽彩色 IR（段 0 等）原本就沒有貼齊，兩種 MODE 的輸入相同。
# 輸出（不覆寫）：<OUT_DIR>/{IR,EO}.json＝{影像鍵: {'old': [...], 'new': [...]}}，以及 summary.json。
# 只讀測試影像與我們自己的預測，不讀任何測試標註。
import collections, json, os, pathlib, sys, time
import cv2
import numpy as np

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/edgesnap-20261112b'))
sys.path.insert(1, str(ROOT/'code_releases/combo-b111890/src'))
import edge_snap as ES  # noqa: E402
from spkit.post.mask_snap import snap_quads, refine_quads  # noqa: E402
from spkit.data.ironbow import IronbowLUT, is_colored  # noqa: E402

MODE = globals().get('MODE', 'raw'); MODS = globals().get('MODS', ('IR', 'EO'))
OUT_DIR = ROOT/globals().get('OUT_DIR', 'runs/geometry_v13'); LIMIT = globals().get('LIMIT', 0)
OFF = {'IR': -0.25, 'EO': 0.0}
HYB = {'IR': (0.5, 0.5), 'EO': (0.5, 1.0)}
if OUT_DIR.exists():
    raise SystemExit(f'refusing to overwrite {OUT_DIR}')
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
lut = IronbowLUT.load(str(ROOT/'data/derived/ironbow_lut.json'))
test_root = ROOT/'data/test/9_30_test_set'
seg0 = set(load(ROOT/'runs/selftrain_seg0_r2/summary.json')['fold_of_frame'])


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


def hybrid(img, quads, mod):
    full, info = ES.edge_snap(img, quads, outer_offset=OFF[mod], outer_weight=1.0, midline_weight=1.0)
    wo, wm = HYB[mod]
    part, _ = ES.edge_snap(img, quads, outer_offset=OFF[mod], outer_weight=wo, midline_weight=wm)
    iso = [inf['edges'] == 'oooo' and inf['status'] == 'snapped' for inf in info]
    return [a if f else b for a, b, f in zip(full, part, iso)], iso


def iou(a, b):
    from shapely.geometry import Polygon
    pa, pb = Polygon(a), Polygon(b)
    if not pa.is_valid:
        pa = pa.buffer(0)
    if not pb.is_valid:
        pb = pb.buffer(0)
    inter = pa.intersection(pb).area
    return inter / max(pa.area + pb.area - inter, 1e-9)


OUT_DIR.mkdir(parents=True)
summary = {'mode': MODE}
for mod in MODS:
    doc = load(ROOT/f'runs/submit/v5c/det_{mod.lower()}.json'); meta = doc['meta']
    keys = sorted(doc['pred']); keys = keys[:LIMIT] if LIMIT else keys
    res, stats = {}, collections.defaultdict(list)
    n_iso = collections.Counter(); mism = 0; t0 = time.time()
    for k in keys:
        img = cv2.imread(str(test_root/k), cv2.IMREAD_COLOR)
        colored = False
        if mod == 'IR' and is_colored(img):
            colored = True; img = cv2.cvtColor(lut.to_gray(img), cv2.COLOR_GRAY2BGR)
        if colored != bool(doc['raw'][k]['colored']):
            raise SystemExit(f'colored flag mismatch {k}')
        saved = [np.asarray(o['points'], np.float64) for o in doc['pred'][k]]
        inputs = saved
        if MODE == 'raw' and not colored:
            rq = np.asarray(doc['raw'][k]['quads'], np.float64).reshape(-1, 4, 2); rc = doc['raw'][k]['conf']
            q0 = [rq[i] for i in range(len(rq)) if rc[i] >= meta['conf']]
            q1 = [q0[i] for i in small_keep(q0, img.shape, meta['small_frac'])]
            sq, src = snap_quads(img, [q.astype(np.float32) for q in q1], use_contour=True)
            if meta['refine'] > 0 and sq:
                sq = refine_quads(img, sq, radius=meta['refine'])
            k2 = small_keep(sq, img.shape, meta['small_frac'])
            final = [np.asarray(sq[i], np.float64) for i in k2]; srcf = [src[i] for i in k2]
            if len(final) != len(saved) or any(np.abs(a - b).max() > 1e-3 for a, b in zip(final, saved)):
                mism += 1; inputs = saved  # 重建不一致就退回以存檔的框為輸入
            else:
                inputs = [q1[s] if s >= 0 else f for s, f in zip(srcf, final)]
        new, iso = hybrid(img, inputs, mod)
        if len(new) != len(saved):
            raise SystemExit(f'length changed {k}')
        part = 'seg0' if (mod == 'IR' and pathlib.Path(k).stem in {pathlib.Path(x).stem for x in seg0}) else (
            'pseudocolor_other' if colored else ('gray' if mod == 'IR' else 'EO'))
        for a, b, f in zip(saved, new, iso):
            stats[part].append(iou(a, b)); n_iso[part] += int(f)
        res[k] = {'old': [a.tolist() for a in saved], 'new': [np.asarray(b, np.float64).tolist() for b in new]}
    (OUT_DIR/f'{mod}.json').write_text(json.dumps(res), encoding='utf-8')
    summary[mod] = {'images': len(keys), 'raw_reconstruction_mismatch_images': mism, 'sec': round(time.time() - t0),
                    'by_part': {p: {'n': len(v), 'isolated': n_iso[p], 'iou_old_new_median': round(float(np.median(v)), 4),
                                    'iou_old_new_p10': round(float(np.percentile(v, 10)), 4), 'unchanged_frac': round(float(np.mean(np.array(v) > 0.9999)), 3)}
                                for p, v in stats.items()}}
    print(json.dumps({mod: summary[mod]}), flush=True)
(OUT_DIR/'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
