# 【11/28 03:58】這支的結論已被 experiments.md「03:52 模擬寫實度重查」取代；保留供對照，取樣已改成只取偽彩色影格的切片（未重跑）。
# 經 stdin 送到 5090（只讀，CPU）：段 0 模擬寫實度的客觀量尺（11/28：改用量化指標評估寫實度，不只靠看圖）。
# 真實＝段 0 部署切片（v5c crops_ir，隨機 2,000）；模擬＝同一批訓練模組（隨機 250 張訓練影格的模組）用三種成像：
#   old（現行：等化＋色度 1/4＋JPEG，無飽和）、sat_c2（最熱 0.8～2% 用相機白飽和＋色度 1/2）、sat_c1（最熱 0.4～1.0%＋色度 1/1）。
# 每張切片算 10 個與內容較無關的統計量；報各量的 KS 距離（真實 vs 模擬）與「真假分辨器」交叉驗證 AUC（邏輯迴歸，特徵標準化，5 折）。
import json, pathlib, sys, random
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
sys.path.insert(0, str(ROOT / 'code_releases' / 'hardneg-fb291de' / 'src'))
from spkit.data.ironbow import IronbowLUT, equalize_frame, chroma_down_bgr, BLACK_T
from spkit.data.crops import ordered_quad, frame_scale, warp_module
from spkit.data.labelme import load_train_gt
lut = IronbowLUT.load(str(ROOT / 'data/derived/ironbow_lut.json'), fast=True); lut.mode = 'nearest'
pal = np.asarray(lut.palette, np.float32)
rng = random.Random(1128)
FEAT = ['f254', 'f220_249', 'p99', 'p50', 'iqr', 'grad', 'hf', 'levels', 'p01', 'edge_dark']


def feats(g):
    g = np.asarray(g).astype(np.float32); inner = g[6:-6, 4:-4]
    gx = cv2.Sobel(inner, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(inner, cv2.CV_32F, 0, 1, ksize=3)
    lap = cv2.Laplacian(inner, cv2.CV_32F)
    return [float((inner >= 250).mean()), float(((inner >= 220) & (inner < 250)).mean()), float(np.percentile(inner, 99)), float(np.median(inner)),
            float(np.percentile(inner, 75) - np.percentile(inner, 25)), float(np.mean(np.hypot(gx, gy))), float(np.mean(np.abs(lap)) / (inner.std() + 1.0)),
            float(len(np.unique(inner.astype(np.uint8)))), float(np.percentile(inner, 1)), float(np.mean(g[:, :3]) - np.median(inner))]


def render(G1, mode):
    eq = equalize_frame(G1); m = eq > BLACK_T
    idx = np.zeros(eq.shape, np.int64)
    idx[m] = np.round((eq[m].astype(np.float64) - (BLACK_T + 1)) * (len(pal) - 1) / (255 - BLACK_T - 1)).astype(np.int64)
    col = np.rint(pal[np.clip(idx, 0, len(pal) - 1)]).clip(0, 255).astype(np.uint8); col[~m] = 0
    cd = 4
    if mode != 'old':
        q = rng.uniform(0.8, 2.0) if mode == 'sat_c2' else rng.uniform(0.4, 1.0)
        thr = float(np.percentile(G1[m], 100.0 - q)); col[m & (G1 >= thr)] = (245, 252, 245)
        cd = 2 if mode == 'sat_c2' else 1
    col = chroma_down_bgr(col, cd)
    ok, buf = cv2.imencode('.jpg', col, [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    return lut.to_gray(cv2.imdecode(buf, cv2.IMREAD_COLOR))


dep = np.load(ROOT / 'runs/submit/v5c/crops_ir/crops_IR.npy', mmap_mode='r')
# 11/28 更正：只取段 0（偽彩色影格）的切片；舊版從全部測試切片取樣，約一半不是段 0，當時的數字作廢。
import csv
_rows = list(csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8')))
_color = {}
def _is_color(key):
    if key not in _color:
        im = cv2.imread(str(ROOT / 'data' / key), cv2.IMREAD_COLOR)
        _color[key] = bool(im is not None and np.std(im.astype(np.float32), axis=2).mean() >= 8)
    return _color[key]
_seg0 = [int(r['idx']) for r in _rows if _is_color(r['key'])]
real = np.array([feats(dep[i, 0]) for i in sorted(rng.sample(_seg0, 2000))])
tr = ROOT / 'data/train/9_16_train_set/train'
gt = load_train_gt(str(tr), modalities=('IR',))
keys = sorted(gt); rng.shuffle(keys)
sim = {'old': [], 'sat_c2': [], 'sat_c1': []}
for k in keys[:250]:
    g0 = cv2.imread(str(tr / 'IR' / 'image' / pathlib.Path(k).name), cv2.IMREAD_GRAYSCALE)
    objs = gt[k]; quads = [ordered_quad(cv2.boxPoints(cv2.minAreaRect(np.array(o['points'], np.float32))).astype(np.float32)) for o in objs]
    s = frame_scale(quads, 61.0)
    G1 = cv2.resize(g0, (max(1, int(round(g0.shape[1] * s))), max(1, int(round(g0.shape[0] * s)))), interpolation=cv2.INTER_AREA) if s < 1.0 else g0
    sx, sy = G1.shape[1] / g0.shape[1], G1.shape[0] / g0.shape[0]
    pick = [j for j, o in enumerate(objs) if o['label'] in ('solar_panel', 'hotspot')]
    pick = rng.sample(pick, min(8, len(pick)))
    for mode in sim:
        gg = render(G1, mode)
        for j in pick:
            sim[mode].append(feats(warp_module(gg, quads[j] * np.array([sx, sy], np.float32), 80, 128)))


def ks(a, b):
    a = np.sort(a); b = np.sort(b); v = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, v, side='right') / len(a) - np.searchsorted(b, v, side='right') / len(b))))


def cv_auc(X0, X1):
    X = np.vstack([X0, X1]); y = np.r_[np.zeros(len(X0)), np.ones(len(X1))]
    mu, sd = X.mean(0), X.std(0) + 1e-6; X = (X - mu) / sd
    idx = np.arange(len(y)); np.random.default_rng(0).shuffle(idx); folds = np.array_split(idx, 5); scores = np.zeros(len(y))
    for f in folds:
        trn = np.setdiff1d(idx, f); w = np.zeros(X.shape[1]); b = 0.0
        for _ in range(400):   # 邏輯迴歸（梯度下降＋L2）
            z = X[trn] @ w + b; p = 1 / (1 + np.exp(-z)); g = p - y[trn]
            w -= 0.1 * (X[trn].T @ g / len(trn) + 1e-3 * w); b -= 0.1 * g.mean()
        scores[f] = X[f] @ w + b
    pos, neg = scores[y == 1], scores[y == 0]
    allv = np.concatenate([pos, neg]); _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    cs = np.cumsum(cnt); r = ((cs - cnt + cs - 1) / 2.0)[inv]
    return round(float((r[:len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg))), 3)


out = {'n_real': len(real), 'n_sim_each': len(sim['old']), 'features': FEAT,
       'real_median': [round(float(x), 4) for x in np.median(real, 0)]}
for mode, v in sim.items():
    v = np.array(v)
    out[f'{mode}_median'] = [round(float(x), 4) for x in np.median(v, 0)]
    out[f'{mode}_KS'] = [round(ks(real[:, i], v[:, i]), 3) for i in range(len(FEAT))]
    out[f'{mode}_disc_AUC_all'] = cv_auc(real, v)
    out[f'{mode}_disc_AUC_no_top'] = cv_auc(real[:, 3:], v[:, 3:])   # 拿掉頂端三個量，看剩下的落差
print(json.dumps(out))
