# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（只用 CPU）。
# 檢查塗黑方式是否因標籤而不同（訓練集，有標註）：同一張影像裡，熱點模組與正常模組的多邊形，
#   (1) 是否更常被黑縫隔開成獨立區塊；(2) 多邊形外側 1–3 像素環帶的黑色比例；(3) 多邊形內部的黑色比例；
#   (4) 多邊形頂點數；(5) 多邊形面積相對同影像正常模組中位數。
# 若某項在兩類之間差很多，代表標註／塗黑流程對熱點有系統性差異（要先確認後才決定能不能用）。只讀訓練標註與影像。
import collections, json, os, pathlib, sys
import cv2
import numpy as np

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
from spkit.data.labelme import load_train_gt  # noqa: E402
from spkit.data.splits import load_groups  # noqa: E402

train_root = ROOT/'data/train/9_16_train_set/train'
groups = load_groups(str(ROOT/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
gt = load_train_gt(str(train_root), modalities=('IR',))
stats = collections.defaultdict(lambda: collections.defaultdict(list))
for k, objs in gt.items():
    labs = {o['label'] for o in objs}
    if 'hotspot' not in labs:
        continue  # 只看同時有熱點與正常模組的影像，排除場域差異
    img = cv2.imread(str(train_root/'IR'/'image'/pathlib.Path(k).name), cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue
    m = (img > 8).astype(np.uint8)
    n, cc = cv2.connectedComponents(m, connectivity=4)
    H, W = m.shape
    norm_areas = [cv2.contourArea(np.asarray(o['points'], np.float32)) for o in objs if o['label'] == 'solar_panel' and len(o['points']) >= 3]
    med = float(np.median(norm_areas)) if norm_areas else 1.0
    comp_count = collections.Counter()
    owners = []
    for o in objs:
        q = np.round(np.asarray(o['points'], np.float32)).astype(np.int32)
        pm = np.zeros((H, W), np.uint8); cv2.fillPoly(pm, [q], 1)
        lab = cc[(pm > 0) & (m > 0)]
        ow = int(np.bincount(lab, minlength=n)[1:].argmax()) + 1 if lab.size else -1
        owners.append((o, pm, ow)); comp_count[ow] += 1
    g = groups.get(pathlib.Path(k).stem, '?')
    for o, pm, ow in owners:
        lab = o['label']
        dil = cv2.dilate(pm, np.ones((7, 7), np.uint8))
        ring = (dil > 0) & (pm == 0)
        stats[lab]['isolated'].append(float(comp_count.get(ow, 0) == 1))
        stats[lab]['ring_black'].append(float((m[ring] == 0).mean()) if ring.any() else np.nan)
        stats[lab]['inside_black'].append(float((m[pm > 0] == 0).mean()) if pm.any() else np.nan)
        stats[lab]['n_vertices'].append(len(o['points']))
        stats[lab]['area_rel'].append(cv2.contourArea(np.asarray(o['points'], np.float32)) / max(med, 1.0))
        stats[lab]['group'].append(g)
out = {}
for lab, d in stats.items():
    out[lab] = {'n': len(d['isolated']), 'groups': dict(collections.Counter(d['group']))}
    for f in ('isolated', 'ring_black', 'inside_black', 'n_vertices', 'area_rel'):
        v = np.array(d[f], float); v = v[np.isfinite(v)]
        out[lab][f] = [round(float(np.mean(v)), 4), round(float(np.median(v)), 4)]
# 分群比較（排除場域混雜）：同一群裡熱點與正常模組的差
by_group = {}
for g in sorted(set(stats['hotspot']['group'])):
    row = {}
    for lab in ('hotspot', 'solar_panel'):
        idx = [j for j, gg in enumerate(stats[lab]['group']) if gg == g]
        row[lab] = {'n': len(idx)}
        for f in ('isolated', 'ring_black'):
            v = np.array([stats[lab][f][j] for j in idx], float); v = v[np.isfinite(v)]
            row[lab][f] = round(float(np.mean(v)), 4) if len(v) else None
    by_group[g] = row
out['by_group'] = by_group
print(json.dumps(out, ensure_ascii=False, indent=1))
