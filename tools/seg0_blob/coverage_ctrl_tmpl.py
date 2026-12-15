# 經 stdin 送到 5090（只讀）：漏框檢查的正對照。隨機挑 200 張測試影像，各拿掉一個框（不在影像邊上的），
# 用同一套規則（非黑區沒被框蓋到、面積 ≥0.4×框面積中位數、短邊 ≥0.4×框短邊中位數）看抓不抓得回來（候選區塊和拿掉的框 IoU ≥0.3）。
import base64, json, random, sys, zlib, pathlib, collections
import cv2
import numpy as np
ROOT = pathlib.Path(sys.executable).parents[2]
D = json.loads(zlib.decompress(base64.b64decode(r"""__BLOB__""")).decode('utf-8'))
B, CLS = D['boxes'], D['cls']
test_root = ROOT / 'data/test/9_30_test_set'
rng = random.Random(0)
keys = [k for k, v in B.items() if len(v) >= 3]
rng.shuffle(keys)
res = collections.Counter(); by = collections.defaultdict(collections.Counter)
for k in keys[:200]:
    img = cv2.imread(str(test_root / k), cv2.IMREAD_COLOR)
    if img is None:
        continue
    H, W = img.shape[:2]
    polys = [np.array(p, np.float32).reshape(-1, 2) for p in B[k]]
    inner = [j for j, q in enumerate(polys) if q[:, 0].min() > 3 and q[:, 1].min() > 3 and q[:, 0].max() < W - 4 and q[:, 1].max() < H - 4]
    if not inner:
        continue
    drop = rng.choice(inner)
    nb = (img.max(axis=2) > 8).astype(np.uint8)
    nb = cv2.morphologyEx(nb, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); nb = cv2.morphologyEx(nb, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    bm = np.zeros_like(nb); areas, shorts = [], []
    for j, q in enumerate(polys):
        r = cv2.minAreaRect(q); areas.append(r[1][0] * r[1][1]); shorts.append(min(r[1]))
        if j != drop:
            cv2.fillPoly(bm, [np.round(q).astype(np.int32)], 1)
    ma, ms = float(np.median(areas)), float(np.median(shorts))
    unc = cv2.morphologyEx((nb & (1 - bm)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(unc, 8)
    dm = np.zeros_like(nb); cv2.fillPoly(dm, [np.round(polys[drop]).astype(np.int32)], 1)
    hit = False
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]; w, h = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        if a >= 0.4 * ma and min(w, h) >= 0.4 * ms:
            comp = (lab == i)
            inter = float((comp & (dm > 0)).sum()); uni = float((comp | (dm > 0)).sum())
            if uni and inter / uni >= 0.3:
                hit = True; break
    g = ('EO' if '/EO/' in k else 'IR|' + CLS.get(pathlib.Path(k).stem, '?'))
    by[g]['n'] += 1; by[g]['hit'] += hit
    res['n'] += 1; res['hit'] += hit
print(json.dumps({'total': dict(res), 'by_group': {g: dict(v) for g, v in by.items()}}, ensure_ascii=False))
