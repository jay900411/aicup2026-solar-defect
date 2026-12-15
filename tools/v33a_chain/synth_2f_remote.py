# 經 stdin 送到 5090（臂 2f，11/27 02:16 登記 7080d3c）：完整合成（函式同 41 號預覽）。改進：表面不要太光滑、黑邊深淺要自然、要照格子放。
# 正例兩型：框住型（一格亮格＋小白點＋四周柔和框、角落淡＋外圈亮暈）、影子型（亮格＋一側深帶，偶爾第二側淡）。
# 負例（同影格同變亮）：框住型配「原板子」、影子型配「只有那條暗帶、沒有亮格」；四成板子（正負一樣）加淡淡的規則格縫。避開短邊中心兩格。
# 第二版：段 0 版本畫在成像後的灰階（模型輸入那層，深度可控），再加質感（框沿周長粗細變化與斷口、灰階階梯化、雜訊）；原解析度畫在原圖。量法：已知位置的四邊剖面（同 frame_measure）。
import base64, csv, json, math, pathlib, random, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
sys.path.insert(0, str(ROOT / 'code_releases' / 'hardneg-fb291de' / 'src'))
from spkit.data.crops import ordered_quad, warp_module, frame_scale, context_crop, relative_temperature
from spkit.data.ironbow import IronbowLUT, equalize_frame, chroma_down_bgr, BLACK_T, render_he_pseudocolor
from spkit.data.labelme import load_train_gt
from spkit.data.splits import load_groups
REAL = json.loads(r"""{}""")   # {'V1': [[key, y, x, s], ...], 'V2': [...]}
P = json.loads(r"""{"V1": {"inc": [20, 40], "spk": [30, 55], "dspk": [20, 45], "halo": [15, 35], "ring": [22, 36], "grid": [6, 14]}, "V2": {"inc": [20, 40], "spk": [30, 55], "dspk": [20, 45], "halo": [10, 25], "band": [70, 110], "grid": [6, 14]}}""")
lut = IronbowLUT.load(str(ROOT / 'data/derived/ironbow_lut.json'), fast=True); lut.mode = 'nearest'
pal = np.asarray(lut.palette, np.float32)
tr = ROOT / 'data/train/9_16_train_set/train'
gt = load_train_gt(str(tr), modalities=('IR',))
groups = load_groups(str(ROOT / 'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
frames = [k for k in sorted(gt) if groups.get(stem(k)) not in ('G02', 'G03', 'G04') and groups.get(stem(k))]
SC = 4
YY, XX = np.mgrid[0:60 * SC, 0:100 * SC].astype(np.float32) / SC   # 正則：x＝長軸 0..100（切片直向）、y＝短軸 0..60（切片橫向）；每格 10


def box(o):
    return ordered_quad(cv2.boxPoints(cv2.minAreaRect(np.array(o['points'], np.float32))).astype(np.float32))


def canon_M(q):
    d01, d12 = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1])
    dst = q if d01 >= d12 else np.roll(q, -1, axis=0)
    src = np.float32([[0, 0], [100 * SC, 0], [100 * SC, 60 * SC], [0, 60 * SC]])
    return cv2.getPerspectiveTransform(src, dst.astype(np.float32)), min(d01, d12)


def brighten(img, q, mode, lvl, rng):
    H, W = img.shape
    msk = np.zeros((H, W), np.float32); cv2.fillPoly(msk, [np.round(q).astype(np.int32)], 1.0)
    if mode == 'whole':
        med = float(np.median(img[msk > 0])); out = img + (lvl - med) * msk
        return np.clip(np.where(msk > 0, lvl + 0.5 * (out - lvl), img), 0, 250)
    if mode == 'mid':
        return np.clip(img + rng.uniform(10, 30) * msk, 0, 250)
    return img


def taper(u, a, b, f):
    t = np.clip((u - a) / max(b - a, 1e-6), 0, 1)
    return np.clip(np.minimum(t, 1 - t) / f, 0, 1) * ((u >= a) & (u <= b))



def make_halo(rng, ax0, ay0, ax1, ay1):   # 2f：光圈——方塊（含框）外圍一圈較亮、外緣圓且漸淡（σ 0.4～0.9 格），亮度不均
    dx = np.maximum(np.maximum(ax0 - XX, XX - ax1), 0); dy = np.maximum(np.maximum(ay0 - YY, YY - ay1), 0)
    h = np.exp(-(dx ** 2 + dy ** 2) / (2 * rng.uniform(4, 9) ** 2))
    fld = cv2.resize(np.random.default_rng(rng.randrange(1 << 30)).random((5, 8)).astype(np.float32), (100 * SC, 60 * SC), interpolation=cv2.INTER_CUBIC)
    return h * np.clip(0.5 + 0.8 * fld, 0.2, 1.3)


def pick_cell(rng):
    while True:
        cx, cy = rng.randrange(10), rng.randrange(6)
        if not (cx in (0, 9) and cy in (2, 3)):   # 避開短邊中心兩格
            return cx, cy


def shapes(rng, kind):
    cx, cy = pick_cell(rng); fill = rng.uniform(0.85, 1.0)
    x0 = cx * 10 + (1 - fill) * 5; y0 = cy * 10 + (1 - fill) * 5; x1 = x0 + 10 * fill; y1 = y0 + 10 * fill
    sq = ((XX >= x0) & (XX < x1) & (YY >= y0) & (YY < y1)).astype(np.float32)
    spk = np.zeros_like(sq)
    if rng.random() < 0.75:
        for _ in range(rng.choice([1, 2, 3, 4])):
            px, py = rng.uniform(x0 + 1.5, x1 - 1.5), rng.uniform(y0 + 1.5, y1 - 1.5)
            spk += (((XX - px) ** 2 + (YY - py) ** 2) <= rng.uniform(0.6, 1.1) ** 2)
    ring = np.zeros_like(sq); halo = np.zeros_like(sq); band = np.zeros_like(sq)
    if kind == 'V1':   # 四周一圈框、角落淡；外圈亮暈
        t = rng.uniform(1.5, 2.5)
        outer = ((XX >= x0 - t) & (XX < x1 + t) & (YY >= y0 - t) & (YY < y1 + t)).astype(np.float32)
        ring = np.clip(outer - sq, 0, 1)
        cornerfade = np.minimum(taper(XX, x0 - t, x1 + t, 0.22), 1.0) + np.minimum(taper(YY, y0 - t, y1 + t, 0.22), 1.0)
        ring = ring * np.clip(cornerfade - 0.35, 0.15, 1.0)
        fld = cv2.resize(np.random.default_rng(rng.randrange(1 << 30)).random((6, 10)).astype(np.float32), (100 * SC, 60 * SC), interpolation=cv2.INTER_CUBIC)
        ring = ring * np.clip(0.45 + 0.9 * fld, 0.0, 1.3)   # 沿周長粗細／深淺不均，局部斷開
        halo = make_halo(rng, x0 - t, y0 - t, x1 + t, y1 + t) * (1 - outer)
    else:              # 影子型：一側深帶（切片左右＝正則 y 兩側占 85%）
        w = rng.uniform(2.0, 3.5)
        side = rng.choice([1, 3]) if rng.random() < 0.85 else rng.choice([0, 2])
        sides = [0.0] * 4; sides[side] = 1.0
        if rng.random() < 0.3:
            sides[(side + rng.choice([1, 3])) % 4] = rng.uniform(0.25, 0.5)
        band = (sides[0] * ((XX >= x0 - w) & (XX < x0)) * taper(YY, y0, y1, 0.15) + sides[2] * ((XX >= x1) & (XX < x1 + w)) * taper(YY, y0, y1, 0.15)
                + sides[1] * ((YY >= y0 - w) & (YY < y0)) * taper(XX, x0, x1, 0.15) + sides[3] * ((YY >= y1) & (YY < y1 + w)) * taper(XX, x0, x1, 0.15))
        if rng.random() < 0.5:   # 2f：影子型一半也從光暈裡出來
            halo = make_halo(rng, x0, y0, x1, y1) * (1 - np.clip(band * 3, 0, 1)) * (1 - sq)
    grid = np.zeros_like(sq)
    if rng.random() < 0.4:
        gw = rng.uniform(0.5, 0.9)
        grid = (((XX % 10) < gw) | ((XX % 10) > 10 - gw) | ((YY % 10) < gw) | ((YY % 10) > 10 - gw)).astype(np.float32) * rng.uniform(0.3, 0.6)
    b = 0.6 * SC
    g = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), b)  # noqa: E731
    fld2 = cv2.resize(np.random.default_rng(rng.randrange(1 << 30)).random((12, 20)).astype(np.float32), (100 * SC, 60 * SC), interpolation=cv2.INTER_CUBIC)
    blob = sq * np.clip(0.1 + 1.3 * fld2, 0.0, 1.4)   # 2f：亮格內部起伏更大
    dspk = np.zeros_like(sq)
    if rng.random() < 0.8:   # 2f：框內不規則的暗點（框內要有不規則的更亮點或暗點）
        for _ in range(rng.choice([1, 2, 3])):
            px, py = rng.uniform(x0 + 1.2, x1 - 1.2), rng.uniform(y0 + 1.2, y1 - 1.2)
            rx, ry = rng.uniform(0.6, 1.5), rng.uniform(0.6, 1.5)
            dspk += ((((XX - px) / rx) ** 2 + ((YY - py) / ry) ** 2) <= 1.0)
    return {'sq': g(blob), 'spk': g(spk), 'dspk': g(np.clip(dspk, 0, 1)), 'ring': g(ring), 'halo': g(halo), 'band': g(band), 'grid': g(grid), 'sq0': sq}


def layer_for(sh, kind, A, pos):
    L = -A['grid'] * sh['grid']
    if kind == 'V1':
        if pos:
            L = L + A['inc'] * sh['sq'] + A['spk'] * sh['spk'] - A['dspk'] * sh['dspk'] + A['halo'] * sh['halo'] - A['ring'] * sh['ring']
    else:
        L = L - A['band'] * sh['band']
        if pos:
            L = L + A['inc'] * sh['sq'] + A['spk'] * sh['spk'] - A['dspk'] * sh['dspk'] + A['halo'] * sh['halo']
    return L


def warp_layer(L, q, shape):
    H, W = shape
    M, _ = canon_M(q)
    msk = np.zeros((H, W), np.float32); cv2.fillPoly(msk, [np.round(q).astype(np.int32)], 1.0)
    return cv2.warpPerspective(L.astype(np.float32), M, (W, H), flags=cv2.INTER_LINEAR) * msk


def render_eq(G1, layer):
    eq = equalize_frame(G1).astype(np.float32); m = eq > BLACK_T
    eq2 = np.clip(eq + layer, BLACK_T + 1, 255)
    idx = np.zeros(eq.shape, np.int64)
    idx[m] = np.round((eq2[m] - (BLACK_T + 1)) * (len(pal) - 1) / (255 - BLACK_T - 1)).astype(np.int64)
    col = np.rint(pal[np.clip(idx, 0, len(pal) - 1)]).clip(0, 255).astype(np.uint8); col[~m] = 0
    col = chroma_down_bgr(col, 4)
    ok, buf = cv2.imencode('.jpg', col, [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)




def softclip(x):   # 2f：亮端軟頂（>235 以 tanh 逼近 255），整片亮時框內仍保留亮暗起伏，不會整格死白
    x = np.asarray(x, np.float32)
    return np.where(x > 235, 235 + 20 * np.tanh((x - 235) / 20), np.maximum(x, 0))


def texture(base, lay, rng):  # 畫在成像後灰階：加上圖層 → 圖層範圍內灰階階梯化（最近色反查的離散階）＋雜訊＋0.5 px 模糊
    out = softclip(base + lay)
    m = np.abs(lay) > 1.0
    if m.any():
        step = rng.uniform(3, 7)
        q = np.round(out / step) * step + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(1.5, 3.0), out.shape)
        out = np.where(m, q, out)
        out = np.where(m, cv2.GaussianBlur(out.astype(np.float32), (0, 0), 0.5), out)
    return np.clip(out, 0, 255).astype(np.uint8)


def side_profiles(g, y, x, s):
    cy, cx = y + s / 2.0, x + s / 2.0; res = []
    for (dy, dx) in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        prof = []
        for d in range(-6, 7):
            if dx:
                xx = int(round(cx + dx * s / 2.0 + dx * d)); y0, y1 = int(cy - 0.3 * s), int(cy + 0.3 * s) + 1
                prof.append(float(g[max(0, y0):min(128, y1), min(79, max(0, xx))].mean()))
            else:
                yy = int(round(cy + dy * s / 2.0 + dy * d)); x0, x1 = int(cx - 0.3 * s), int(cx + 0.3 * s) + 1
                prof.append(float(g[min(127, max(0, yy)), max(0, x0):min(80, x1)].mean()))
        p = np.array(prof); ref = 0.5 * (p[:3].mean() + p[-3:].mean()); res.append(float(ref - p[3:10].min()))
    return sorted(res, reverse=True)


def emit(nat, s61, rows_nat, rows_61, i, G, G61, q, sx, sy, k, j, kind, frame_prefix):
    q1 = q * np.array([sx, sy], np.float32)
    nat[i, 0] = warp_module(G, q, 80, 128); nat[i, 1] = context_crop(G, q, 80, 128)[0]
    s61[i, 0] = warp_module(G61, q1, 80, 128); s61[i, 1] = context_crop(G61, q1, 80, 128)[0]
    lab = 'hotspot' if kind.startswith('pos') else 'solar_panel'
    for rows, gg, qq in ((rows_nat, G, q), (rows_61, G61, q1)):
        rt, rp_, rm = relative_temperature(gg, qq)
        rows.append({'idx': i, 'key': f'synth/{stem(k)}/{j}/{kind}', 'frame': f'{frame_prefix}{i}', 'group': 'EXT', 'obj': 0, 'label': lab, 'cat': '',
                     'eo_crack_count': 0, 'rel_mean': f'{rt:.2f}', 'rel_p95': f'{rp_:.2f}', 'intra_max': f'{rm:.2f}', 'quad': ''})


def cands(objs, need):
    c = [j for j, o in enumerate(objs) if o['label'] == 'solar_panel']
    c = [j for j in c if min(np.linalg.norm(box(objs[j])[1] - box(objs[j])[0]), np.linalg.norm(box(objs[j])[2] - box(objs[j])[1])) >= 12]
    return c if len(c) >= need else None



import tempfile, time
t0 = time.time()
OUT = pathlib.Path(tempfile.gettempdir()) / 'aicup_synth'
rng = random.Random(20261202)
NP = 1500 * 2
natP = np.lib.format.open_memmap(str(OUT / 'synth2f_pair_native.npy'), mode='w+', dtype=np.uint8, shape=(NP, 2, 128, 80))
s61P = np.lib.format.open_memmap(str(OUT / 'synth2f_pair_s61.npy'), mode='w+', dtype=np.uint8, shape=(NP, 2, 128, 80))
rnP, r6P, PREV = [], [], []
i = 0; fi = 0; order2 = frames[:]; rng.shuffle(order2); npair = 0
while i < NP:
    k = order2[fi % len(order2)]; fi += 1
    objs = gt[k]; cand = cands(objs, 2)
    if cand is None:
        continue
    kind = 'V1' if npair % 2 == 0 else 'V2'
    jp, jn = rng.sample(cand, 2); quads = [box(o) for o in objs]
    mode = rng.choices(['whole', 'mid', 'none'], [0.5, 0.3, 0.2])[0]
    g0 = cv2.imread(str(tr / 'IR' / 'image' / pathlib.Path(k).name), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    lvl = min(250.0, float(np.percentile(g0, 99.5)) + rng.uniform(2, 12))
    for j in (jp, jn):
        g0 = brighten(g0, quads[j], mode, lvl, random.Random(rng.randrange(1 << 30)))
    sh = shapes(rng, kind); amp = {kk: rng.uniform(*v) for kk, v in P[kind].items()}
    Gb = g0.copy(); H, W = Gb.shape; s = frame_scale(quads, 61.0)
    Gp = np.clip(softclip(Gb + warp_layer(layer_for(sh, kind, amp, True), quads[jp], (H, W)) + warp_layer(layer_for(sh, kind, amp, False), quads[jn], (H, W))), 0, 255).astype(np.uint8)
    G1 = cv2.resize(Gb.astype(np.uint8), (max(1, int(round(W * s))), max(1, int(round(H * s)))), interpolation=cv2.INTER_AREA) if s < 1.0 else Gb.astype(np.uint8)
    sx, sy = G1.shape[1] / W, G1.shape[0] / H
    q1p, q1n = quads[jp] * np.array([sx, sy], np.float32), quads[jn] * np.array([sx, sy], np.float32)
    lay = warp_layer(layer_for(sh, kind, amp, True), q1p, G1.shape) + warp_layer(layer_for(sh, kind, amp, False), q1n, G1.shape)
    base = lut.to_gray(render_he_pseudocolor(G1, lut.palette, 95, 4)).astype(np.float32)
    g61 = texture(base, lay, rng)
    emit(natP, s61P, rnP, r6P, i, Gp, g61, quads[jp], sx, sy, k, jp, f'pos_{kind}', 'synthf2_'); i += 1
    emit(natP, s61P, rnP, r6P, i, Gp, g61, quads[jn], sx, sy, k, jn, f'neg_{kind}', 'synthf2_'); i += 1
    if mode == 'whole' and sum(1 for p in PREV if p[1] == kind) < 6:
        PREV.append((i - 2, kind))
    npair += 1
natP.flush(); s61P.flush(); nP = i
print('pairs', nP, round(time.time() - t0), 's', file=sys.stderr, flush=True)
def merge(src_dir, parts, name):
    d = OUT / name; d.mkdir(exist_ok=True)
    src = np.load(str(src_dir / 'crops_IR.npy'), mmap_mode='r'); n0 = len(src)
    tot = n0 + sum(n for _, _, n in parts)
    out = np.lib.format.open_memmap(str(d / 'crops_IR.npy'), mode='w+', dtype=np.uint8, shape=(tot,) + src.shape[1:])
    for a in range(0, n0, 4000):
        b = min(a + 4000, n0); out[a:b] = src[a:b]
    rows = list(csv.DictReader(open(src_dir / 'manifest_IR.csv', encoding='utf-8')))
    assert [int(r['idx']) for r in rows] == list(range(n0)), 'source manifest idx not 0..n-1'
    fields = list(rows[0].keys()); off = n0
    with open(d / 'manifest_IR.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
        for arr, srows, n in parts:
            out[off:off + n] = arr[:n]
            for r in srows[:n]:
                rr = dict(r); rr['idx'] = off + int(r['idx']); w.writerow({c: rr.get(c, '') for c in fields})
            off += n
    out.flush()
    assert off == tot
    return str(d), tot



paths = {'native': merge(OUT / 'merged2bi_native', [(natP, rnP, nP)], 'merged2f_native'), 'sim': merge(OUT / 'merged2bi_s61', [(s61P, r6P, nP)], 'merged2f_s61')}


def T(a, s):
    t = cv2.cvtColor(cv2.resize(np.asarray(a), (100, 160), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    cv2.rectangle(t, (0, 0), (100, 11), (0, 0, 0), -1); cv2.putText(t, s, (2, 8), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (255, 255, 255), 1, cv2.LINE_AA); return t


blocks = []
for kind in ('V1', 'V2'):
    ts = []
    for x, kd in PREV:
        if kd == kind:
            ts += [T(s61P[x, 0], f'{kind} POS s61'), T(s61P[x + 1, 0], f'{kind} NEG s61')]
    hdr = np.zeros((16, 12 * 104, 3), np.uint8); cv2.putText(hdr, f'2f training pairs {kind} (whole-bright, s61 = model input): POS | NEG', (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    line = []
    for t in ts[:12]:
        line += [t, np.full((160, 4, 3), 40, np.uint8)]
    line = np.concatenate(line, 1)
    if line.shape[1] < 12 * 104:
        line = np.concatenate([line, np.zeros((160, 12 * 104 - line.shape[1], 3), np.uint8)], 1)
    blocks += [hdr, line[:, :12 * 104]]
ok, buf = cv2.imencode('.jpg', np.concatenate(blocks, 0), [cv2.IMWRITE_JPEG_QUALITY, 92])
print('SYNTH2F ' + json.dumps({'n_pair': nP, 'n_pos': sum(r['label'] == 'hotspot' for r in r6P), 'paths': paths, 'seconds': time.time() - t0, 'sheet': base64.b64encode(buf.tobytes()).decode()}))
