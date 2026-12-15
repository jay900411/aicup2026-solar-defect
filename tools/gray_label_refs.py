"""灰階 VLM 官方示範池：訓練側同景熱點／正常各一片，抽樣不由配對列數或重拍次數決定。"""
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import PurePosixPath


def bounds(points):
    if len(points) < 3 or any(len(p) != 2 or not all(isfinite(n) for n in p) for p in points):
        raise ValueError('無效的官方模組多邊形')
    xs, ys = zip(*points)
    box = min(xs), min(ys), max(xs), max(ys)
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError('官方模組外接框沒有面積')
    return box


def crop_window(b):
    x0, y0, x1, y1 = b
    side = max(x1 - x0, y1 - y0, 8.) * 2.
    x = round((x0 + x1)/2 - side/2); y = round((y0 + y1)/2 - side/2)
    return x, y, x + round(side), y + round(side)


def intersects(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


@dataclass
class ReferenceBank:
    pools: dict   # 航次 → 實體表編號 → [(熱點物件鍵, 可搭配正常物件鍵), ...]
    labels: dict  # 僅示範物件鍵的官方標籤
    groups: dict  # 所有官方影格的航次；不用待判圖的標籤

    def draw(self, query_frame, rng):
        if query_frame not in self.groups:
            raise ValueError('待判影格不在這次實驗的航次清單內')
        options = sorted(g for g in self.pools if g != self.groups[query_frame])
        if not options:
            raise ValueError('沒有與待判題不同航次的正式示範')
        entities = self.pools[rng.choice(options)]
        views = entities[rng.choice(sorted(entities))]
        hot, normals = rng.choice(views)
        pair = [hot, rng.choice(normals)]
        return pair[::-1] if rng.randrange(2) else pair

    def counts(self):
        return {g: {'ids': len(entities), 'hot_views': sum(map(len, entities.values())),
                    'pairs': sum(len(normals) for views in entities.values() for _, normals in views)}
                for g, entities in sorted(self.pools.items())}


def build_bank(gt, groups, split, entity_of, held_fold):
    """gt 僅可給該折全部訓練影格；與 held_fold 不相符的輸入直接拒絕，不在此默默補、刪影格。"""
    if (set(groups) != set(split) or type(held_fold) is not int or held_fold not in (1, 2, 3, 4)
            or held_fold not in split.values() or any(type(f) is not int or f not in (1, 2, 3, 4) for f in split.values())):
        raise ValueError('航次與灰階分折清單不符')
    group_fold = {}
    for fr, g in groups.items():
        if not g or group_fold.setdefault(g, split[fr]) != split[fr]:
            raise ValueError('航次缺失或跨折')
    required = {f'train/IR/image/{fr}.jpg' for fr, f in split.items() if f != held_fold}
    if set(gt) != required:
        raise ValueError('示範池需恰好包含切分中所有訓練影格，不能含留出影格')
    pools = defaultdict(lambda: defaultdict(list)); labels = {}; source_of_entity = {}
    for key, rows in sorted(gt.items()):
        fr = PurePosixPath(key).stem; group = groups[fr]
        hot = [(i, bounds(o['points'])) for i, o in enumerate(rows) if o['label'] == 'hotspot']
        if not hot:
            continue
        normal = [(j, bounds(o['points'])) for j, o in enumerate(rows) if o['label'] == 'solar_panel']
        clean = [(j, b) for j, b in normal if not any(intersects(crop_window(b), h) for _, h in hot)]
        for i, box in hot:
            h = key, i; eid = entity_of.get(f'{fr}|{i}')
            if not isinstance(eid, str) or not eid or source_of_entity.setdefault(eid, group) != group:
                raise ValueError(f'{fr}|{i} 缺少實體編號，或同一表內編號跨來源航次')
            w = crop_window(box)
            partners = tuple((key, j) for j, b in clean if not intersects(w, b))
            if not partners:
                raise ValueError(f'{fr}|{i} 沒有同景且不互相入鏡的正常搭配')
            pools[group][eid].append((h, partners)); labels[h] = rows[i]['label']
            for n in partners:
                labels[n] = rows[n[1]]['label']
    if len(pools) < 2:
        raise ValueError('某些訓練航次將無法取得別趟航次的示範')
    return ReferenceBank({g: dict(e) for g, e in pools.items()}, labels, dict(groups))


def audit():
    """訓練資料環境的 CPU 核對：先分折再開標註，只列原始供應數，不讀模型分數。"""
    import hashlib
    import json
    import os
    import sys
    from pathlib import Path
    root = Path(os.environ.get('SP_ROOT') or Path(sys.executable).parents[2])
    sys.path.insert(0, str(root/'code_releases/vlmhn-5bd76ec/src'))
    from spkit.data.labelme import load_train_gt
    from spkit.data.splits import load_groups
    groups = load_groups(str(root/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
    split = json.loads((root/'data/derived/split_gray4.json').read_text(encoding='utf-8'))
    ids = json.loads((root/'runs/research_20261125/hot_entities_gtidx.json').read_text(encoding='utf-8'))
    for fold in (1, 2, 3, 4):
        frames = sorted(fr for fr in split if split[fr] != fold)
        gt = load_train_gt(str(root/'data/train/9_16_train_set/train'), frames=frames, modalities=('IR',))
        b = build_bank(gt, groups, split, ids, fold)
        members = sorted((key, i, n[1]) for entities in b.pools.values() for views in entities.values()
                         for (key, i), normals in views for n in normals if n[0] == key)
        if len(members) != sum(s['pairs'] for s in b.counts().values()):
            raise ValueError('有範例配對不是來自同一影格')
        digest = hashlib.sha256(json.dumps(members, separators=(',', ':')).encode()).hexdigest()
        print(json.dumps({'fold': fold, 'sources': b.counts(), 'min_other_sources': min(len(set(b.pools)-{g}) for g in groups.values()),
                          'pair_set_sha256': digest}))


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=audit.__doc__)
    p.add_argument('--audit', required=True, action='store_true'); p.parse_args()
    audit()
