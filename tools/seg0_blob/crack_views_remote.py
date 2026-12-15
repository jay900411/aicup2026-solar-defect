# 經 stdin 送到 5090（只讀）：任務 #195——訓練集裡同一片裂縫板被重拍時，是不是每一張都標了裂縫（給段 1 那 14 個裂縫的私有期決定）。
#   做法：每個航次（G01、G07，另附 G04）裡，沒標裂縫的 EO 影格，找影格編號最近的有裂縫影格，用 ORB 特徵＋RANSAC 求單應矩陣，
#   把裂縫框映過去，看在那張裡跟哪個官方標註框重疊最多（IoU）、標的是什麼（正常＝那一張沒標裂縫、但板子在畫面裡）。
#   正對照：有裂縫的影格之間互映，映到的應該是裂縫框（IoU 高）——驗證對齊方法本身準。
import json, pathlib, sys, collections
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
sys.path.insert(0, str(ROOT / 'code_releases' / 'hardneg-fb291de' / 'src'))
from spkit.data.labelme import load_train_gt  # noqa: E402
from spkit.data.splits import load_groups  # noqa: E402
tr = ROOT / 'data/train/9_16_train_set/train'
ge = load_train_gt(str(tr), modalities=('EO',))
grp = load_groups(str(ROOT / 'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
G = collections.defaultdict(list)
for k in ge:
    G[grp.get(stem(k))].append(k)
orb = cv2.ORB_create(5000); bf = cv2.BFMatcher(cv2.NORM_HAMMING)
cache = {}


def feat(k):
    if k not in cache:
        im = cv2.imread(str(tr / 'EO' / 'image' / pathlib.Path(k).name), cv2.IMREAD_GRAYSCALE)
        s = 1600.0 / max(im.shape); im2 = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im
        kp, de = orb.detectAndCompute(im2, None); cache[k] = (kp, de, s if s < 1 else 1.0, im.shape)
    return cache[k]


def homog(a, b):
    ka, da, sa, _ = feat(a); kb, db, sb, _ = feat(b)
    if da is None or db is None:
        return None, 0
    m = [x for x, y in (p for p in bf.knnMatch(da, db, k=2) if len(p) == 2) if x.distance < 0.75 * y.distance]
    if len(m) < 12:
        return None, len(m)
    pa = np.float32([ka[x.queryIdx].pt for x in m]) / sa; pb = np.float32([kb[x.trainIdx].pt for x in m]) / sb
    H, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 6.0)
    return H, int(inl.sum()) if inl is not None else 0


def iou(p, q):
    p = cv2.convexHull(np.float32(p)); q = cv2.convexHull(np.float32(q))
    a, _ = cv2.intersectConvexConvex(p, q); u = cv2.contourArea(p) + cv2.contourArea(q) - a
    return float(a / u) if u > 0 else 0.0


def best(poly, objs):
    r = max(((iou(poly, o['points']), o['label']) for o in objs), default=(0.0, None)); return r


out = {}
for g in ('G07', 'G01', 'G04'):
    ks = sorted(G.get(g, []), key=stem)
    crack = [k for k in ks if any(o['label'] == 'crack' for o in ge[k])]
    other = [k for k in ks if k not in set(crack)]
    res = {'frames': len(ks), 'crack_frames': len(crack), 'no_crack_frames': len(other), 'pos_control': [], 'views': []}
    idx = {k: i for i, k in enumerate(ks)}
    if g == 'G04':
        other = other[:40]
    for k in other:
        c = min(crack, key=lambda x: abs(idx[x] - idx[k])) if crack else None
        if c is None:
            continue
        H, n = homog(c, k)
        for o in [o for o in ge[c] if o['label'] == 'crack']:
            if H is None or n < 25:
                res['views'].append({'frame': stem(k), 'from': stem(c), 'inliers': n, 'result': 'no_align'}); continue
            P = cv2.perspectiveTransform(np.float32(o['points']).reshape(-1, 1, 2), H).reshape(-1, 2)
            w, h = ge[k][0]['w'], ge[k][0]['h'] if ge[k] else (None, None)
            cen = P.mean(0); inside = bool(0 <= cen[0] < float(ge[k][0]['w']) and 0 <= cen[1] < float(ge[k][0]['h'])) if ge[k] else False
            b = best(P, ge[k])
            res['views'].append({'frame': stem(k), 'from': stem(c), 'inliers': n, 'inside': inside, 'best_iou': round(b[0], 2), 'label': b[1]})
    for i, k in enumerate(crack[:30]):
        c = min([x for x in crack if x != k], key=lambda x: abs(idx[x] - idx[k]), default=None)
        if c is None:
            continue
        H, n = homog(c, k)
        if H is None or n < 25:
            res['pos_control'].append({'frame': stem(k), 'inliers': n, 'result': 'no_align'}); continue
        for o in [o for o in ge[c] if o['label'] == 'crack']:
            P = cv2.perspectiveTransform(np.float32(o['points']).reshape(-1, 1, 2), H).reshape(-1, 2)
            b = best(P, ge[k]); res['pos_control'].append({'frame': stem(k), 'inliers': n, 'best_iou': round(b[0], 2), 'label': b[1]})
    out[g] = res
print(json.dumps(out, ensure_ascii=False))
