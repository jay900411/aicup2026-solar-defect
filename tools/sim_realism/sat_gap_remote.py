# 經 stdin 送到 5090（只讀）：整張影格層級的飽和落差。真實段 0 影格（測試集偽彩色原圖反查灰階）vs 模擬（訓練影格縮到段 0 尺度後偽彩色成像再反查）：
# 每張影格裡灰階 ≥250（色盤頂端）的像素比例、≥240 的比例。只算非黑像素。各取 60 張。
import json, pathlib, sys, random
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
sys.path.insert(0, str(ROOT / 'code_releases' / 'hardneg-fb291de' / 'src'))
from spkit.data.ironbow import IronbowLUT, render_he_pseudocolor
from spkit.data.crops import ordered_quad, frame_scale
from spkit.data.labelme import load_train_gt
lut = IronbowLUT.load(str(ROOT / 'data/derived/ironbow_lut.json'), fast=True); lut.mode = 'nearest'
seg = json.loads((ROOT / 'docs/ops/test_segments.json').read_text(encoding='utf-8')) if (ROOT / 'docs/ops/test_segments.json').exists() else None
te = ROOT / 'data/test'
cands = sorted(p for p in te.rglob('*.jpg') if '\\IR\\' in str(p) or '/IR/' in str(p))
rng = random.Random(0)
real = []
for p in rng.sample(cands, min(200, len(cands))):
    col = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if col is None or col.ndim != 3:
        continue
    sat = np.std(col.astype(np.float32), axis=2).mean()
    if sat < 8:     # 只取偽彩色（灰階影像的三通道幾乎相同）
        continue
    g = lut.to_gray(col); m = g > 20
    real.append([float((g[m] >= 250).mean()), float((g[m] >= 240).mean())])
    if len(real) >= 60:
        break
tr = ROOT / 'data/train/9_16_train_set/train'
gt = load_train_gt(str(tr), modalities=('IR',))
keys = sorted(gt); rng.shuffle(keys)
sim = []
for k in keys[:60]:
    g0 = cv2.imread(str(tr / 'IR' / 'image' / pathlib.Path(k).name), cv2.IMREAD_GRAYSCALE)
    quads = [ordered_quad(cv2.boxPoints(cv2.minAreaRect(np.array(o['points'], np.float32))).astype(np.float32)) for o in gt[k]]
    s = frame_scale(quads, 61.0)
    G1 = cv2.resize(g0, (max(1, int(round(g0.shape[1] * s))), max(1, int(round(g0.shape[0] * s)))), interpolation=cv2.INTER_AREA) if s < 1.0 else g0
    g = lut.to_gray(render_he_pseudocolor(G1, lut.palette, 95, 4)); m = g > 20
    sim.append([float((g[m] >= 250).mean()), float((g[m] >= 240).mean())])
q = lambda v: [round(float(np.percentile(v, x)) * 100, 3) for x in (10, 25, 50, 75, 90)]  # noqa: E731
print(json.dumps({'n_real': len(real), 'n_sim': len(sim),
                  'real_pct_ge250_p10_25_50_75_90': q([a for a, b in real]), 'real_pct_ge240': q([b for a, b in real]),
                  'sim_pct_ge250_p10_25_50_75_90': q([a for a, b in sim]), 'sim_pct_ge240': q([b for a, b in sim])}))
