"""正式 Qwen3-VL adapter 的資料選取；先排除保留群組，再抽正常樣本。"""
import collections
import math
import random


def select_training_rows(rows, held_out_groups, normal_per_group=100, seed=1701, scores=None):
    if type(normal_per_group) is not int or normal_per_group < 1:
        raise ValueError('normal_per_group must be a positive integer')
    scores = scores or {}
    held_out_groups = set(held_out_groups)
    grouped = collections.defaultdict(list)
    seen = set()
    for row in rows:
        mod = row.get('mod')
        if mod not in ('EO', 'IR') or not row.get('key', '').startswith(f'train/{mod}/image/'):
            raise ValueError('only correctly identified training images are allowed')
        allowed = ('solar_panel', 'crack') if mod == 'EO' else ('solar_panel', 'hotspot')
        if row.get('label') not in allowed or not row.get('group'):
            raise ValueError('invalid training label or group')
        identity = (row['key'], int(row['obj']))
        if identity in seen:
            raise ValueError(f'duplicate training object: {identity}')
        seen.add(identity)
        if row['group'] not in held_out_groups:
            grouped[(mod, row['group'])].append(row)
    rng = random.Random(seed)
    selected = []
    identity = lambda row: (row['key'], int(row['obj']))
    for group in sorted(grouped):
        pool = sorted(grouped[group], key=identity)
        selected.extend(row for row in pool if row['label'] != 'solar_panel')
        negatives = [row for row in pool if row['label'] == 'solar_panel']
        scored = [row for row in negatives if identity(row) in scores]
        for row in scored:
            p = scores[identity(row)]
            if not math.isfinite(p) or not 0 <= p <= 1:
                raise ValueError('invalid training-only mining score')
        hard = sorted(scored, key=lambda row: (-scores[identity(row)], identity(row)))[:normal_per_group // 2]
        used = {identity(row) for row in hard}
        rest = [row for row in negatives if identity(row) not in used]
        selected.extend(hard)
        selected.extend(rng.sample(rest, min(len(rest), normal_per_group-len(hard))))
    return sorted(selected, key=identity)
