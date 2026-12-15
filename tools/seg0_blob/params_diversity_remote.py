# 經 stdin 送到 5090（只讀）：1) 正式模型的參數量（逐張量加總）；2) 訓練集熱點背後有幾片不同的實體模組（跨影格配對）。
import collections, json, sys, pathlib, csv
import torch
ROOT = pathlib.Path(sys.executable).parents[2]
out = {}
for rel in ('runs/cls/ir_rect_noctx_all/ep12.pt', 'runs/cls/eo_rect_all/last.pt'):
    ck = torch.load(ROOT / rel, map_location='cpu', weights_only=False)
    sd = ck['model']
    out[rel] = {'params': int(sum(v.numel() for v in sd.values() if hasattr(v, 'numel') and v.dtype.is_floating_point)), 'arch': ck.get('arch'), 'in_chans': ck.get('in_chans')}
from ultralytics import YOLO  # noqa: E402
for rel in ('runs/det/ir_foldA/weights/best.pt', 'runs/det/eo_foldA/weights/best.pt', 'runs/det/eo_foldD_b2/weights/best.pt'):
    m = YOLO(str(ROOT / rel))
    out[rel] = {'params': int(sum(p.numel() for p in m.model.parameters())), 'task': m.task}
# 熱點實體：runs/research_20261125/hot_entities_gtidx.json＝{frame|gt_obj: 實體編號}
E = json.loads((ROOT / 'runs/research_20261125/hot_entities_gtidx.json').read_text(encoding='utf-8'))
man = list(csv.DictReader(open(ROOT / 'data/derived/crops_rect/manifest_IR.csv', encoding='utf-8')))
hot = {(r['frame'], int(r['obj']) // 2): r['group'] for r in man if r['label'] == 'hotspot'}
by_g = collections.defaultdict(lambda: [0, set(), 0])
for (fr, o), g in hot.items():
    e = E.get(f'{fr}|{o}')
    by_g[g][0] += 1
    if e is None:
        by_g[g][2] += 1
    else:
        by_g[g][1].add(e)
out['hot_entities'] = {g: {'views': v[0], 'entities': len(v[1]), 'views_without_entity': v[2]} for g, v in sorted(by_g.items())}
out['hot_entities_total'] = {'views': sum(v[0] for v in by_g.values()), 'entities': len(set().union(*[v[1] for v in by_g.values()])), 'no_entity': sum(v[2] for v in by_g.values())}
print(json.dumps(out, ensure_ascii=False))
