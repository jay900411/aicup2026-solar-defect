# 經 stdin 送到 5090（只讀）：真實段 0 偽彩色影格裡，反查灰階 ≥250 的像素實際 BGR 值（中位數、分位數）；對照色盤頂端 3 格；
# 再測：把這個顏色當飽和色（整片、色度 1/4＋JPEG q95 往返）後反查是多少。
import json, pathlib, sys, random
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
sys.path.insert(0, str(ROOT / 'code_releases' / 'hardneg-fb291de' / 'src'))
from spkit.data.ironbow import IronbowLUT, chroma_down_bgr
lut = IronbowLUT.load(str(ROOT / 'data/derived/ironbow_lut.json'), fast=True); lut.mode = 'nearest'
te = ROOT / 'data/test'
cands = sorted(p for p in te.rglob('*.jpg') if '\\IR\\' in str(p) or '/IR/' in str(p))
rng = random.Random(1); px = []
for p in rng.sample(cands, min(300, len(cands))):
    col = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if col is None or np.std(col.astype(np.float32), axis=2).mean() < 8:
        continue
    g = lut.to_gray(col); sel = col[g >= 250]
    if len(sel):
        px.append(sel[rng.sample(range(len(sel)), min(200, len(sel)))])
    if len(px) >= 40:
        break
P = np.concatenate(px, 0).astype(np.float32)
out = {'n_px': int(len(P)), 'bgr_median': np.median(P, 0).round(1).tolist(), 'bgr_p10': np.percentile(P, 10, 0).round(1).tolist(), 'bgr_p90': np.percentile(P, 90, 0).round(1).tolist(),
       'pal_top3': np.asarray(lut.palette)[-3:].round(1).tolist()}
c0 = np.median(P, 0).round().astype(np.uint8)
for name, c in (('median_white', c0), ('pure_white', np.array([255, 255, 255], np.uint8))):
    img = np.zeros((64, 64, 3), np.uint8); img[:] = np.asarray(lut.palette)[128].round().astype(np.uint8); img[:, 24:] = c
    cc = chroma_down_bgr(img, 4); ok, buf = cv2.imencode('.jpg', cc, [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]); cc = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    gg = lut.to_gray(cc)
    out[f'{name}_after_roundtrip_gray_median_interior'] = int(np.median(gg[:, 40:])); out[f'{name}_frac_ge250_interior'] = round(float((gg[:, 40:] >= 250).mean()), 3)
    out[f'{name}_frac_ge250_near_edge'] = round(float((gg[:, 24:32] >= 250).mean()), 3)
print(json.dumps(out))
