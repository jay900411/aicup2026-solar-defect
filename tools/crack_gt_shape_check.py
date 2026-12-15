# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（只用 CPU，唯讀訓練標註）。
# 裂縫標註的形狀：是整片模組的四邊形（和 solar_panel 一樣大），還是只框裂縫那一小塊？
#   對每個 crack 多邊形算：頂點數、面積相對同影像 solar_panel 中位數面積的比例、和最近的 solar_panel 多邊形的 IoU、
#   是否和某個 solar_panel 重疊（同一片模組同時有 solar_panel 與 crack 兩個標註）。熱點也照算一份當對照。
import collections, json, os, pathlib, sys
import numpy as np
from shapely.geometry import Polygon

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
from spkit.data.labelme import load_train_gt  # noqa: E402

train_root = ROOT/'data/train/9_16_train_set/train'
gt = load_train_gt(str(train_root))
out = {}
for cls in ('crack', 'hotspot'):
    for mod in ('EO', 'IR'):
        rows = []
        for k, objs in gt.items():
            if f'/{mod}/' not in k:
                continue
            panels = [Polygon(o['points']).buffer(0) for o in objs if o['label'] == 'solar_panel' and len(o['points']) >= 3]
            med = float(np.median([p.area for p in panels])) if panels else float('nan')
            allmods = [Polygon(o['points']).buffer(0) for o in objs if len(o['points']) >= 3]
            for o in objs:
                if o['label'] != cls or len(o['points']) < 3:
                    continue
                q = Polygon(o['points']).buffer(0)
                ious = [q.intersection(p).area / max(q.union(p).area, 1e-9) for p in panels]
                inside = [q.intersection(p).area / max(q.area, 1e-9) for p in panels]
                rows.append({'nv': len(o['points']), 'area_ratio': q.area / med if med == med and med > 0 else float('nan'),
                             'best_iou_panel': max(ious) if ious else 0.0, 'max_inside_panel': max(inside) if inside else 0.0,
                             'n_panels': len(panels), 'n_objs': len(allmods)})
        if not rows:
            continue
        ar = np.array([r['area_ratio'] for r in rows], float); iou = np.array([r['best_iou_panel'] for r in rows]); ins = np.array([r['max_inside_panel'] for r in rows])
        q = lambda v: [round(float(np.nanpercentile(v, p)), 3) for p in (10, 50, 90)]
        out[f'{cls}_{mod}'] = {'n': len(rows), 'vertices_hist': dict(collections.Counter(r['nv'] for r in rows).most_common(6)),
                               'area_ratio_to_panel_median_q10_50_90': q(ar), 'best_iou_with_a_panel_q10_50_90': q(iou),
                               'frac_mostly_inside_a_panel(>0.8)': round(float(np.mean(ins > 0.8)), 3),
                               'frac_overlapping_a_panel_iou>0.5': round(float(np.mean(iou > 0.5)), 3)}
print('CRACK_SHAPE', json.dumps(out, ensure_ascii=False, indent=1))
