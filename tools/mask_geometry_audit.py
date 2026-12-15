# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行（只用 CPU）。
# 框幾何稽核：資料集影像在模組以外塗黑，「非黑區域」和標註框的關係決定貼齊能把框修到多準。
#   A. 訓練集（有標註）：每個航次群抽樣，量
#      (1) 非黑區域被標註框聯集覆蓋的比例、標註框落在非黑區域的比例（兩者都接近 1 → 塗黑就是照標註框塗的）；
#      (2) 每個連通區塊含幾片標註模組（1 片＝模組間有黑縫，可逐片貼齊；多片＝密集陣列連成一塊）；
#      (3) 單片區塊用輪廓四邊形（貼齊的做法）對標註框的官方計分 r、s。
#   B. 測試集：段 0 偽彩色（目前不貼齊）與灰階（已貼齊），量每個區塊含幾個我們的模組框，
#      並在單片區塊以區塊輪廓當代理，算現用框的 r、s；另算「若貼齊」框會移動多少（與現用框的 IoU）。
# 只讀訓練標註、測試影像與我們自己的預測，不讀任何測試標註；不寫任何檔案。
import collections, json, os, pathlib, random, sys
import cv2
import numpy as np
from shapely.geometry import Polygon

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
from spkit.post.mask_snap import nonblack_mask, contour_quad_of_mask, min_area_quad_of_mask, snap_quads
from spkit.data.ironbow import IronbowLUT
from spkit.data.labelme import load_train_gt, frame_ids
from spkit.data.splits import load_groups

PER_GROUP = globals().get('PER_GROUP', 25)
TEST_GRAY_N = globals().get('TEST_GRAY_N', 150)
rng = random.Random(0)
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))


def poly(pts):
    p = Polygon([(float(x), float(y)) for x, y in pts])
    return p if p.is_valid else p.buffer(0)


def rs(pred_pts, gt_pts):
    """官方計分的單片版本：r＝IoU×交集/GT 面積，s＝IoU（孤立模組沒有其他同類 GT 的重疊懲罰）。"""
    p, g = poly(pred_pts), poly(gt_pts)
    if p.area <= 0 or g.area <= 0:
        return 0.0, 0.0
    inter = p.intersection(g).area
    iou = inter / (p.area + g.area - inter)
    return iou * inter / g.area, iou


def comp_stats(mask, polys_pts):
    n, cc = cv2.connectedComponents(mask, connectivity=4)
    H, W = mask.shape
    owner = []
    for pts in polys_pts:
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(np.asarray(pts, np.float32)).astype(np.int32)], 1)
        lab = cc[(m > 0) & (mask > 0)]
        owner.append(int(np.bincount(lab, minlength=n)[1:].argmax()) + 1 if lab.size else -1)
    cnt = collections.Counter(o for o in owner if o > 0)
    return cc, owner, cnt


def size_bucket(c):
    return '1' if c == 1 else ('2-4' if c <= 4 else ('5-20' if c <= 20 else '>20'))


# ---------- A. 訓練集 ----------
train_root = ROOT/'data/train/9_16_train_set/train'
groups = load_groups(str(ROOT/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
outA = {}
for mod in ('IR', 'EO'):
    have = set(frame_ids(str(train_root), mod))
    by_g = collections.defaultdict(list)
    for fr, g in groups.items():
        if fr in have:
            by_g[g].append(fr)
    for g in sorted(by_g):
        frs = sorted(by_g[g]); rng.shuffle(frs); frs = frs[:PER_GROUP]
        gt = load_train_gt(str(train_root), frames=frs, modalities=(mod,))
        agg = collections.Counter(); r_snap, s_snap, buckets = [], [], collections.Counter(); labels = collections.Counter()
        for k, objs in gt.items():
            img = cv2.imread(str(train_root/mod/'image'/(pathlib.Path(k).name)), cv2.IMREAD_COLOR)
            if img is None or not objs:
                continue
            mask = nonblack_mask(img)
            H, W = mask.shape
            U = np.zeros((H, W), np.uint8)
            pts_list = [o['points'] for o in objs if len(o['points']) >= 3]
            for pts in pts_list:
                cv2.fillPoly(U, [np.round(np.asarray(pts, np.float32)).astype(np.int32)], 1)
            agg['mask'] += int(mask.sum()); agg['U'] += int(U.sum()); agg['both'] += int((mask & U).sum())
            cc, owner, cnt = comp_stats(mask, pts_list)
            for o in objs:
                labels[o['label']] += 1
            for pts, ow in zip(pts_list, owner):
                c = cnt.get(ow, 0) if ow > 0 else 0
                buckets[size_bucket(c) if c else 'none'] += 1
                if c == 1:
                    q = contour_quad_of_mask((cc == ow).astype(np.uint8))
                    if q is None:
                        q = min_area_quad_of_mask((cc == ow).astype(np.uint8))
                    if q is not None:
                        r, s = rs(q, pts); r_snap.append(r); s_snap.append(s)
        tot = sum(buckets.values()) or 1
        outA[f'{mod}:{g}'] = {
            'frames': len(gt), 'gt': tot, 'labels': dict(labels),
            'mask_covered_by_gt': round(agg['both'] / max(agg['mask'], 1), 4),
            'gt_inside_mask': round(agg['both'] / max(agg['U'], 1), 4),
            'modules_per_component': {b: round(n / tot, 3) for b, n in sorted(buckets.items())},
            'snap_isolated_r_s': [round(float(np.mean(r_snap)), 4), round(float(np.mean(s_snap)), 4)] if r_snap else None}

# ---------- B. 測試集 ----------
det_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det = det_doc['pred']
colored = {k: v['colored'] for k, v in det_doc['raw'].items()}
seg0 = set(load(ROOT/'runs/selftrain_seg0_r2/summary.json')['fold_of_frame'])
lut = IronbowLUT.load(str(ROOT/'data/derived/ironbow_lut.json'))
test_root = ROOT/'data/test/9_30_test_set'
gray_keys = sorted(k for k in det if not colored[k]); rng.shuffle(gray_keys)
sets = {'seg0_pseudocolor': sorted(seg0), 'gray_sample': gray_keys[:TEST_GRAY_N]}
outB = {}
for name, keys in sets.items():
    buckets = collections.Counter(); r_cur, s_cur, move_iou, n_mod = [], [], [], 0
    for k in keys:
        img = cv2.imread(str(test_root/k), cv2.IMREAD_COLOR)
        if img is None:
            continue
        if colored[k]:
            img = cv2.cvtColor(lut.to_gray(img), cv2.COLOR_GRAY2BGR)
        mask = nonblack_mask(img)
        quads = [np.asarray(o['points'], np.float32) for o in det[k]]
        n_mod += len(quads)
        cc, owner, cnt = comp_stats(mask, quads)
        for q, ow in zip(quads, owner):
            c = cnt.get(ow, 0) if ow > 0 else 0
            buckets[size_bucket(c) if c else 'none'] += 1
            if c == 1:
                cq = contour_quad_of_mask((cc == ow).astype(np.uint8))
                if cq is None:
                    cq = min_area_quad_of_mask((cc == ow).astype(np.uint8))
                if cq is not None:
                    r, s = rs(q, cq); r_cur.append(r); s_cur.append(s)
        if colored[k] and quads:
            sq, src = snap_quads(img, quads, use_contour=True)
            for q2, i in zip(sq, src):
                if i >= 0:
                    a, b = poly(q2), poly(quads[i])
                    inter = a.intersection(b).area
                    move_iou.append(inter / max(a.area + b.area - inter, 1e-6))
    tot = sum(buckets.values()) or 1
    outB[name] = {'frames': len(keys), 'modules': n_mod,
                  'modules_per_component': {b: round(n / tot, 3) for b, n in sorted(buckets.items())},
                  'current_vs_component_r_s(isolated)': [round(float(np.mean(r_cur)), 4), round(float(np.mean(s_cur)), 4)] if r_cur else None,
                  'n_isolated': len(r_cur),
                  'snap_vs_current_iou(median,p10)': [round(float(np.median(move_iou)), 4), round(float(np.percentile(move_iou, 10)), 4)] if move_iou else None}
print(json.dumps({'train': outA, 'test': outB}, ensure_ascii=False, indent=1))
