"""唯讀：只有新偵測器判與只有 baseline 判的裂縫，在同一張影像裡是不是同一片模組的鄰居（框重疊或相鄰），還是完全不同位置。
也比較新偵測器的原始框和 baseline 的原始框本身的 IoU（不經我們的模組框）。不讀任何標註。"""
import collections, json, os, pathlib, sys
ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
from spkit.eval.kit_metric import to_polygon
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
J = load(ROOT/'runs/research_20261110/joint_mc3_test_scores.json')
det_eo = load(ROOT/'runs/submit/v5c/det_eo_base.json')['pred']
base_eo = load(ROOT/'runs/submit/v5c/pdet_eo_base.json')
bsub = load(ROOT/'runs/baseline_ref/submission.json')
seg_of = {}
for sg in load(ROOT/'runs/explore/test_segments.json'):
    for fr in sg['frames']:
        seg_of[fr] = str(sg['seg']) if sg['seg'] < 8 else 'other'
seg = lambda k: seg_of.get(pathlib.Path(k).stem, '?')
D = {(k, i) for k in det_eo for i, v in enumerate(J['scores']['argmax'][k]) if v >= 0.25}
B = {(k, int(r['obj'])) for k, rows in base_eo.items() if k in det_eo for r in rows if r['p_det'] == 1.0}
poly = lambda k, i: to_polygon(det_eo[k][i]['points'])


def iou(a, b):
    if a is None or b is None or not a.intersects(b):
        return 0.0
    inter = a.intersection(b).area
    return inter / (a.area + b.area - inter)


rows = []
for k, i in sorted(D - B):
    p = poly(k, i)
    partners = [j for kk, j in B if kk == k]
    best = max([(iou(p, poly(k, j)), j) for j in partners], default=(0.0, None))
    near = None
    if partners and p is not None:
        dmin = min(p.distance(poly(k, j)) for j in partners if poly(k, j) is not None)
        near = round(dmin / max(p.length / 4, 1e-6), 2)
    rows.append({'img': pathlib.Path(k).stem, 'seg': seg(k), 'obj': i, 'det_conf': J['scores']['argmax'][k][i],
                 'base_marks_in_same_image': len(partners), 'max_iou_with_base_module': round(best[0], 3), 'gap_in_module_sides': near})
cnt = collections.Counter((r['seg'], 'same image as a base mark' if r['base_marks_in_same_image'] else 'image without base mark') for r in rows)
base_only_imgs = {k for k, _ in B - D}; det_only_imgs = {k for k, _ in D - B}
print(json.dumps({'det_only_rows': rows, 'summary': {f'{a}|{b}': n for (a, b), n in sorted(cnt.items())},
                  'images_with_both_det_only_and_base_only': len(base_only_imgs & det_only_imgs),
                  'det_only_images': len(det_only_imgs), 'base_only_images': len(base_only_imgs)}, ensure_ascii=False, indent=1))
