# 經 stdin 送到 5090（只讀；11/29 晚，照段 0 真實正常板子修模擬成像）：新版成像各開關組合，量「真實段 0 沒旗標 vs 模擬正常」的分真假 AUC。
# 新版成像（相對 build_crops simulate_mode='he'、sim_scale_long=61 的舊流程）：
#   mask_ds：縮小時只平均板子本身（非黑）像素，縮小後遮罩 <0.5 的設回黑——邊界俐落（舊流程把塗黑的大圖整張縮小，邊界混到黑變暗圈）。
#   grad：每片板子在原始灰階上沿短邊加線性漸層，幅度 U(−a, a)（原始灰階單位）。
#   sat：每張影格把板子像素裡最熱的 s%（s～U(0, smax)）設成同一個最高值再等化（模擬頂到白）。
#   blur：切片後在板子內做遮罩正規化的高斯模糊 σ（黑不參與、不會暈進來）；0＝不模糊。
# 其餘同舊流程：整張等化→色盤→色度 1/4→JPEG q95 4:4:4→反查灰階→warp_module 切 128×80。
import csv, json, pathlib, random, sys, time
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
sys.path.insert(0, str(ROOT / 'code_releases' / 'hardneg-fb291de' / 'src'))
from spkit.data.crops import ordered_quad, warp_module, frame_scale  # noqa: E402
from spkit.data.ironbow import IronbowLUT, render_he_pseudocolor, equalize_frame, chroma_down_bgr, BLACK_T  # noqa: E402
from spkit.data.labelme import load_train_gt  # noqa: E402
P = json.loads(r"""__P__""")
FLAGS = set(json.loads(r"""__FLAGS__""")); SEG0 = set(json.loads(r"""__SEG0__"""))
t0 = time.time()
lut = IronbowLUT.load(str(ROOT / 'data/derived/ironbow_lut.json'), fast=True); lut.mode = 'nearest'
tr = ROOT / 'data/train/9_16_train_set/train'
gt = load_train_gt(str(tr), modalities=('IR',))
rng0 = random.Random(1129)
frames = rng0.sample(sorted(gt), P['n_frames'])


def box(o):
    return ordered_quad(cv2.boxPoints(cv2.minAreaRect(np.array(o['points'], np.float32))).astype(np.float32))


def feats(g):
    g = g.astype(np.float32); m = g > 8
    if m.sum() < 200:
        return None
    v = g[m]; p50 = np.percentile(v, 50); p95 = np.percentile(v, 95); p98 = np.percentile(v, 98)
    hp = g - cv2.GaussianBlur(g, (0, 0), 2.0)
    er = cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool); ring = m & ~er
    Ww = g.shape[1]; left = g[:, :Ww // 2][m[:, :Ww // 2]]; right = g[:, Ww // 2:][m[:, Ww // 2:]]
    return [p50, p95 - p50, float((v >= 240).mean()), float((v >= 250).mean()), float(hp[er].std()) if er.any() else 0.0,
            float(np.median(g[ring]) - np.median(g[er])) if er.any() and ring.any() else 0.0,
            float(abs(np.median(left) - np.median(right))) if len(left) and len(right) else 0.0, p98 - p50]


NAMES = ['亮度中位', '片內起伏', '亮白比例≥240', '近飽和比例≥250', '細紋理', '邊緣暗圈', '左右亮度差', '最亮2%離中位']
# 真實段 0 沒旗標：固定 3000 片
man0 = [(pathlib.Path(r['key']).stem, int(r['obj']), int(r['idx'])) for r in csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8'))]
arr0 = np.load(ROOT / 'runs/submit/v5c/crops_ir/crops_IR.npy', mmap_mode='r')
ri = sorted(random.Random(1129).sample([i for s, o, i in man0 if s in SEG0 and f'{s}|{o}' not in FLAGS], 3000))
FR = np.array([f for f in (feats(np.asarray(arr0[i, 0])) for i in ri) if f is not None])


def render_v2(gray, palette, sat_post, rng):
    pal = np.asarray(palette, np.float32)
    eq = equalize_frame(gray)
    m = eq > BLACK_T
    if sat_post > 0 and m.any():
        sp = rng.uniform(0, sat_post); thr = np.percentile(eq[m], 100 - sp)
        eq = eq.copy(); eq[m & (eq >= thr)] = 255
    idx = np.zeros(eq.shape, np.int64)
    idx[m] = np.round((eq[m].astype(np.float64) - (BLACK_T + 1)) * (len(pal) - 1) / (255 - BLACK_T - 1)).astype(np.int64)
    col = np.rint(pal[np.clip(idx, 0, len(pal) - 1)]).clip(0, 255).astype(np.uint8)
    col[~m] = 0
    col = chroma_down_bgr(col, 4)
    ok, buf = cv2.imencode('.jpg', col, [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def mblur(c, s):
    if s <= 0:
        return c
    m = (c > 8).astype(np.float32); g = c.astype(np.float32)
    num = cv2.GaussianBlur(g * m, (0, 0), s); den = cv2.GaussianBlur(m, (0, 0), s)
    out = np.where(m > 0, num / np.maximum(den, 1e-6), 0)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def render(k, cfg, rng):
    g = cv2.imread(str(tr / 'IR' / 'image' / pathlib.Path(k).name), cv2.IMREAD_GRAYSCALE)
    objs = gt[k]; quads = [box(o) for o in objs]
    s = frame_scale(quads, 61.0)
    H0, W0 = g.shape
    nw, nh = (max(1, int(round(W0 * s))), max(1, int(round(H0 * s)))) if s < 1.0 else (W0, H0)
    sx, sy = nw / W0, nh / H0
    gf = g.astype(np.float32)
    if cfg['grad'] > 0:  # 原始解析度上加漸層（只在板子內）
        for q in quads:
            mk = np.zeros(g.shape, np.uint8); cv2.fillPoly(mk, [np.round(q).astype(np.int32)], 1)
            d01, d12 = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1])
            u = (q[2] - q[1]) if d01 >= d12 else (q[1] - q[0]); short = min(d01, d12); u = u / max(np.linalg.norm(u), 1e-6)
            c = q.mean(axis=0); ys, xs = np.nonzero(mk)
            t = ((xs - c[0]) * u[0] + (ys - c[1]) * u[1]) / max(short, 1e-6)
            gf[ys, xs] += rng.uniform(-cfg['grad'], cfg['grad']) * t
    m = (g > 8).astype(np.float32)
    if s < 1.0:
        if cfg['mask_ds']:
            num = cv2.resize(gf * m, (nw, nh), interpolation=cv2.INTER_AREA); den = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_AREA)
            gs = np.where(den >= 0.5, num / np.maximum(den, 1e-6), 0.0)
        else:
            gs = cv2.resize(np.where(m > 0, gf, 0.0), (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        gs = np.where(m > 0, gf, 0.0)
    gs = np.clip(gs, 0, 255)
    nz = cfg.get('noise', 0); cn = cfg.get('colnoise', 0)
    if nz > 0 or cn > 0:  # 段 0 尺度上加感測器雜訊（逐像素）與直條紋（每一欄一個偏移），只加在板子上
        mm = gs > 8
        add = np.zeros_like(gs)
        if nz > 0:
            add += np.random.default_rng(rng.randrange(1 << 30)).normal(0, nz, gs.shape)
        if cn > 0:
            add += np.random.default_rng(rng.randrange(1 << 30)).normal(0, cn, (1, gs.shape[1]))
        gs = np.where(mm, np.clip(gs + add, 9, 255), gs)
    if cfg['sat'] > 0:
        mm = gs > 8; v = gs[mm]
        if v.size:
            sp = rng.uniform(0, cfg['sat']); thr = np.percentile(v, 100 - sp); top = float(v.max())
            gs[mm & (gs >= thr)] = top
    G8 = np.clip(np.rint(gs), 0, 255).astype(np.uint8)
    G8[(gs <= 8) & (gs > 0)] = 9  # 板子內很暗的像素不要變成黑
    G61 = lut.to_gray(render_v2(G8, lut.palette, cfg.get('sat_post', 0), rng))
    pn = cfg.get('postnoise', 0)
    if pn > 0:  # 反查灰階之後（段 0 尺度、切片之前）加逐像素雜訊，只加在板子上
        mm = G61 > 8
        G61 = np.where(mm, np.clip(np.rint(G61.astype(np.float32) + np.random.default_rng(rng.randrange(1 << 30)).normal(0, pn, G61.shape)), 9, 255), G61).astype(np.uint8)
    if cfg.get('erode', 0) > 0:
        nbm = (G61 > 8).astype(np.uint8)
        er = cv2.erode(nbm, np.ones((2 * cfg['erode'] + 1, 2 * cfg['erode'] + 1), np.uint8))
        G61 = np.where(er > 0, G61, 0).astype(np.uint8)
    out = []
    for j, (o, q) in enumerate(zip(objs, quads)):
        if o['label'] != 'solar_panel':
            continue
        q1 = q * np.array([sx, sy], np.float32)
        if cfg.get('shrink', 0) > 0:  # 框往中心縮（兩個方向各縮 shrink 比例），模擬偵測器框比標註外接矩形貼板子
            cc = q1.mean(axis=0); q1 = (cc + (q1 - cc) * (1 - cfg['shrink'])).astype(np.float32)
        c = warp_module(G61, q1, 80, 128)
        out.append(mblur(c, cfg['blur']))
    return out


res = []
for cfg in P['cfgs']:
    rng = random.Random(7)
    crops = []
    for k in frames:
        cs = render(k, cfg, rng)
        crops += random.Random(hash(k) & 0xffff).sample(cs, min(len(cs), P['per_frame']))
    FS = np.array([f for f in (feats(c) for c in crops) if f is not None])
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import StandardScaler
    X = np.vstack([FR, FS]); y = np.r_[np.ones(len(FR)), np.zeros(len(FS))]; Xs = StandardScaler().fit_transform(X)
    auc = float(cross_val_score(LogisticRegression(max_iter=2000), Xs, y, cv=5, scoring='roc_auc').mean())
    single = {n: round(float(cross_val_score(LogisticRegression(max_iter=1000), Xs[:, [j]], y, cv=5, scoring='roc_auc').mean()), 3) for j, n in enumerate(NAMES)}
    med = {n: round(float(np.median(FS[:, j])), 3) for j, n in enumerate(NAMES)}
    p90 = {n: round(float(np.percentile(FS[:, j], 90)), 4) for j, n in enumerate(NAMES) if '比例' in n}
    res.append({'cfg': cfg, 'n_sim': len(FS), 'auc': round(auc, 3), 'single': single, 'median': med, 'p90_sat': p90, 'sec': round(time.time() - t0)})
    print(json.dumps(res[-1], ensure_ascii=False), file=sys.stderr, flush=True)
real_med = {n: round(float(np.median(FR[:, j])), 3) for j, n in enumerate(NAMES)}
real_p90 = {n: round(float(np.percentile(FR[:, j], 90)), 4) for j, n in enumerate(NAMES) if '比例' in n}
print(json.dumps({'real_median': real_med, 'real_p90_sat': real_p90, 'results': res}, ensure_ascii=False))
