# 經 stdin 送到 5090（只讀）：校準段 0 模擬的色度壓縮倍數。比較真實段 0 偽彩色影格（反查灰階）和模擬（訓練影格縮到段 0 尺度、
# 飽和 q∈[0.55,1.4]% 用相機白、色度 1/1、1/2、1/4、JPEG q95）的頂端灰階分布：各區間佔非黑像素的百分比，以及「頂端白的連通塊」邊緣比例。
import json, pathlib, sys, random
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
sys.path.insert(0, str(ROOT / 'code_releases' / 'hardneg-fb291de' / 'src'))
from spkit.data.ironbow import IronbowLUT, equalize_frame, chroma_down_bgr, BLACK_T
from spkit.data.crops import ordered_quad, frame_scale
from spkit.data.labelme import load_train_gt
lut = IronbowLUT.load(str(ROOT / 'data/derived/ironbow_lut.json'), fast=True); lut.mode = 'nearest'
pal = np.asarray(lut.palette, np.float32)
BINS = [(200, 220), (220, 226), (226, 240), (240, 250), (250, 256)]


def hist(g):
    m = g > 20; v = g[m]
    return [float(((v >= a) & (v < b)).mean()) * 100 for a, b in BINS]


def render(G1, q, cd):
    eq = equalize_frame(G1); m = eq > BLACK_T
    idx = np.zeros(eq.shape, np.int64)
    idx[m] = np.round((eq[m].astype(np.float64) - (BLACK_T + 1)) * (len(pal) - 1) / (255 - BLACK_T - 1)).astype(np.int64)
    col = np.rint(pal[np.clip(idx, 0, len(pal) - 1)]).clip(0, 255).astype(np.uint8); col[~m] = 0
    thr = float(np.percentile(G1[m], 100.0 - q)); col[m & (G1 >= thr)] = (245, 252, 245)
    col = chroma_down_bgr(col, cd)
    ok, buf = cv2.imencode('.jpg', col, [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    return lut.to_gray(cv2.imdecode(buf, cv2.IMREAD_COLOR))


te = ROOT / 'data/test'
cands = sorted(p for p in te.rglob('*.jpg') if '\\IR\\' in str(p) or '/IR/' in str(p))
rng = random.Random(2); real = []
for p in rng.sample(cands, min(300, len(cands))):
    col = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if col is None or np.std(col.astype(np.float32), axis=2).mean() < 8:
        continue
    real.append(hist(lut.to_gray(col)))
    if len(real) >= 50:
        break
tr = ROOT / 'data/train/9_16_train_set/train'
gt = load_train_gt(str(tr), modalities=('IR',))
keys = sorted(gt); rng.shuffle(keys)
sims = {1: [], 2: [], 4: []}
for k in keys[:50]:
    g0 = cv2.imread(str(tr / 'IR' / 'image' / pathlib.Path(k).name), cv2.IMREAD_GRAYSCALE)
    quads = [ordered_quad(cv2.boxPoints(cv2.minAreaRect(np.array(o['points'], np.float32))).astype(np.float32)) for o in gt[k]]
    s = frame_scale(quads, 61.0)
    G1 = cv2.resize(g0, (max(1, int(round(g0.shape[1] * s))), max(1, int(round(g0.shape[0] * s)))), interpolation=cv2.INTER_AREA) if s < 1.0 else g0
    q = rng.uniform(0.55, 1.4)
    for cd in sims:
        sims[cd].append(hist(render(G1, q, cd)))
med = lambda L: [round(float(np.median([r[i] for r in L])), 3) for i in range(len(BINS))]  # noqa: E731
print(json.dumps({'bins': BINS, 'real_median_pct': med(real), **{f'sim_chroma{cd}_median_pct': med(v) for cd, v in sims.items()}}))
