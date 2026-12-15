# 經 stdin 送到 5090（只讀測試影像，不寫檔）：官方測試影像在標註框以外已塗黑。用非黑區檢查 v35c 的框：
# 漏框候選＝非黑區裡沒被任何框蓋到、面積 ≥0.4×該影像框面積中位數、短邊 ≥0.4×框短邊中位數的連通區塊；
# 多框候選＝框內非黑比例 <0.3 的框。另報各影像非黑區被框蓋到的比例。依模態與航段類別彙總，附例子。
import base64, json, sys, zlib, pathlib, collections
import cv2
import numpy as np
ROOT = pathlib.Path(sys.executable).parents[2]
D = json.loads(zlib.decompress(base64.b64decode(r"""__BLOB__""")).decode('utf-8'))
B, CLS = D['boxes'], D['cls']
test_root = ROOT / 'data/test/9_30_test_set'
agg = collections.defaultdict(lambda: collections.Counter()); ex_miss, ex_extra = [], []
cov_list = collections.defaultdict(list)
for k, polys in B.items():
    mod = 'EO' if '/EO/' in k else 'IR'; fr = pathlib.Path(k).stem; c = CLS.get(fr, '?')
    g = f'{mod}|{c}' if mod == 'IR' else 'EO'
    img = cv2.imread(str(test_root / k), cv2.IMREAD_COLOR)
    if img is None:
        agg[g]['unreadable'] += 1; continue
    nb = (img.max(axis=2) > 8).astype(np.uint8)
    nb = cv2.morphologyEx(nb, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    nb = cv2.morphologyEx(nb, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    bm = np.zeros_like(nb)
    areas, shorts = [], []
    for p in polys:
        q = np.array(p, np.float32).reshape(-1, 2)
        cv2.fillPoly(bm, [np.round(q).astype(np.int32)], 1)
        r = cv2.minAreaRect(q); areas.append(r[1][0] * r[1][1]); shorts.append(min(r[1]))
    agg[g]['images'] += 1; agg[g]['boxes'] += len(polys)
    nbs = int(nb.sum())
    if nbs:
        cov_list[g].append(float((nb & bm).sum()) / nbs)
    if not polys:
        agg[g]['images_without_boxes_nonblack_px'] += nbs; continue
    ma, ms = float(np.median(areas)), float(np.median(shorts))
    unc = (nb & (1 - bm)).astype(np.uint8)
    unc = cv2.morphologyEx(unc, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(unc, 8)
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]; w, h = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        if a >= 0.4 * ma and min(w, h) >= 0.4 * ms:
            agg[g]['miss_cand'] += 1; agg[g]['miss_cand_area_in_modules'] += a / ma
            if len(ex_miss) < 60:
                ex_miss.append([k, int(st[i, 0]), int(st[i, 1]), int(w), int(h), round(a / ma, 2)])
    for j, p in enumerate(polys):
        q = np.round(np.array(p, np.float32).reshape(-1, 2)).astype(np.int32)
        m1 = np.zeros_like(nb); cv2.fillPoly(m1, [q], 1); s = int(m1.sum())
        if s and (nb & m1).sum() / s < 0.3:
            agg[g]['extra_cand'] += 1
            if len(ex_extra) < 40:
                ex_extra.append([k, j, round(float((nb & m1).sum()) / s, 2)])
out = {g: dict(v) for g, v in agg.items()}
for g, v in cov_list.items():
    a = sorted(v); out[g]['coverage_p05_p50'] = [round(a[len(a) // 20], 4), round(a[len(a) // 2], 4)]
print(json.dumps({'agg': out, 'miss_examples': ex_miss, 'extra_examples': ex_extra}, ensure_ascii=False))
