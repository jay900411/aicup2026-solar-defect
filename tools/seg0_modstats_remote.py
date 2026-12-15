# 11/23 方向 1（跨影格校準）的前置資料（只用 CPU、只讀段 0 測試影像與我們自己的偵測框，自動統計，不讀任何標註）：
# 每張段 0 影格換成色盤階數（ironbow.nearest_index，黑色＝−1），每個偵測模組算：
#   階數分位數 q05,q10,q25,q50,q75,q90,q95,q99、最大值；熱區（模組內最高 2% 像素）有多少比例 ≥250（貼頂）；模組像素數。
# 另存每張影格的非黑階數直方圖（256 格）。輸出 runs/research_20261123/calib/seg0_modstats.json（不覆寫）。
# 前面由主 session 加一行 SEG0 = [...]（164 張影格名）。
import json, pathlib, sys
import numpy as np
import cv2
ROOT = pathlib.Path(sys.executable).parents[2]
sys.path.insert(0, str(ROOT/'code'/'src'))
from spkit.data import ironbow  # noqa: E402
OUT = ROOT/'runs'/'research_20261123'/'calib'; OUT.mkdir(parents=True, exist_ok=True)
outp = OUT/'seg0_modstats.json'
if outp.exists():
    raise SystemExit(f'refusing to overwrite {outp}')
SEG0 = globals()['SEG0']
pal = ironbow.IronbowLUT.load(str(ROOT/'data'/'derived'/'ironbow_lut.json'), fast=False).palette
det = json.loads((ROOT/'runs'/'submit'/'v5c'/'det_ir.json').read_text(encoding='utf-8'))['pred']
QS = (5, 10, 25, 50, 75, 90, 95, 99)
res = {'fields': ['q%02d' % q for q in QS] + ['max', 'top2_sat250', 'npix'], 'frames': {}, 'hist': {}}
for n, fr in enumerate(SEG0):
    k = f'test/IR/image/{fr}.jpg'
    img = cv2.imread(str(ROOT/'data'/'test'/'9_30_test_set'/k), cv2.IMREAD_COLOR)
    if img is None:
        continue
    idx = ironbow.nearest_index(img, pal)
    valid = idx >= 0
    res['hist'][fr] = np.bincount(idx[valid].ravel(), minlength=256)[:256].astype(int).tolist()
    rows = []
    for o in det.get(k, []):
        m = np.zeros(idx.shape, np.uint8)
        cv2.fillPoly(m, [np.round(np.asarray(o['points'], np.float32)).astype(np.int32)], 1)
        v = idx[(m > 0) & valid]
        if v.size < 20:
            rows.append(None); continue
        qs = np.percentile(v, QS)
        top = np.sort(v)[-max(1, int(round(0.02 * v.size))):]
        rows.append([round(float(x), 2) for x in qs] + [int(v.max()), round(float((top >= 250).mean()), 3), int(v.size)])
    res['frames'][fr] = rows
    if n % 20 == 0:
        print(n, fr, len(rows), flush=True)
outp.write_text(json.dumps(res), encoding='utf-8')
print('done', len(res['frames']), 'frames', outp.stat().st_size, 'bytes', flush=True)
