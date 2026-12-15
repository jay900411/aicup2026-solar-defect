# （repo 版 11/29）輸出位置改成資料根目錄 ROOT/runs/synth_keep/aicup_synth；原執行寫到該帳號的 C: 暫存，5090 規定 C: 只放 .ssh/.conda。
# 經 stdin 送到 5090：臂 2g 第三版合成（11/28）。所有圖案畫在「成像前的原始灰階影像」上，再跑和段 0 相同的成像
# （INTER_AREA 縮到模組長邊 61 → 偽彩色等化 → 色度 1/4 → JPEG q95 → 反查灰階）；原路徑版本直接用畫好的原始影像切。
# 依據：67／68 號——官方 G03 長條在原解析度是邊很直的 2 格亮帶，段 0 尺度的「暈開」是成像造成的；在成像後才畫會變成硬邊填滿。
# VARIANT＝'st'（長條）或 'sq'（方塊）；MODE＝'preview'（只畫圖與量測、不寫資料）或 'full'（寫成對樣本並合併）。
# st：正例＝側邊子串長條（75% 寬 1.75～2.1 格、25% 窄 0.6～1.1 格；內側邊 logistic 漸淡 σ 1.8～3.2 單位；65% 近全長、35% 佔 50～90%；
#     兩端漸淡；沿長軸低頻起伏；一半帶 6～25 個小熱點、一半 0～3 個）；負例＝順長軸的短橢圓（全長 1.5～4 格、寬 0.7～1.3 格、
#     60% 貼側邊、角度 ±20°、三成低對比、沒有小熱點）。幅度（原始灰階）正負同分布。背景亮化：無 0.5／中 0.35／整片 0.15（正負同一種）。
# sq：正例＝亮心 0.9～1.4 格（偏移最多半格、避開短邊中點兩格）＋框內亮點與暗點＋1～3 側較冷的細框（厚 1.5～2.5 單位，
#     沿邊從中間往兩端遞減、轉角沒有）＋半數外圈暖暈；負例一半只有那幾段冷框、一半原板。背景亮化同 2f（整片 0.5／中 0.3／無 0.2）。
import base64, csv, json, math, pathlib, random, sys, tempfile, time
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
sys.path.insert(0, str(ROOT / 'code_releases' / 'hardneg-fb291de' / 'src'))
from spkit.data.crops import ordered_quad, warp_module, context_crop, frame_scale, relative_temperature
from spkit.data.ironbow import IronbowLUT, render_he_pseudocolor
from spkit.data.labelme import load_train_gt
from spkit.data.splits import load_groups
VARIANT = 'sq2'; MODE = 'full'
REALK = json.loads(r"""{}""")
t0 = time.time()
lut = IronbowLUT.load(str(ROOT / 'data/derived/ironbow_lut.json'), fast=True); lut.mode = 'nearest'
tr = ROOT / 'data/train/9_16_train_set/train'
gt = load_train_gt(str(tr), modalities=('IR',))
groups = load_groups(str(ROOT / 'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
frames = [k for k in sorted(gt) if groups.get(stem(k)) not in ('G02', 'G03', 'G04') and groups.get(stem(k))]
SC = 4
YY, XX = np.mgrid[0:60 * SC, 0:100 * SC].astype(np.float32) / SC   # 正則：x＝長軸 0..100（切片直向）、y＝短軸 0..60（切片橫向）；每格 10
H, W = 128, 80; CW, CH = W / 6.0, H / 10.0


def box(o):
    return ordered_quad(cv2.boxPoints(cv2.minAreaRect(np.array(o['points'], np.float32))).astype(np.float32))


def canon_M(q):
    d01, d12 = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1])
    dst = q if d01 >= d12 else np.roll(q, -1, axis=0)
    src = np.float32([[0, 0], [100 * SC, 0], [100 * SC, 60 * SC], [0, 60 * SC]])
    return cv2.getPerspectiveTransform(src, dst.astype(np.float32)), min(d01, d12)


def warp_layer(L, q, shape):
    """畫布（正則單位）→ 影像；先依目標像素大小做抗鋸齒模糊，避免細線在取樣時忽有忽無。"""
    Hh, Ww = shape
    M, short = canon_M(q)
    upp = 60.0 / max(short, 1.0)
    if upp > 0.5:
        L = cv2.GaussianBlur(L.astype(np.float32), (0, 0), 0.45 * upp * SC)
    msk = np.zeros((Hh, Ww), np.float32); cv2.fillPoly(msk, [np.round(q).astype(np.int32)], 1.0)
    return cv2.warpPerspective(L.astype(np.float32), M, (Ww, Hh), flags=cv2.INTER_LINEAR) * msk


from spkit.data.ironbow import equalize_frame, chroma_down_bgr, BLACK_T
SATQ = None   # None＝原成像；(lo, hi)＝每張影格飽和比例（%）的均勻範圍
CHROMA = 4   # 飽和版成像的色度壓縮倍數（11/28 校準：真實頂端白 0.84% 落在 1/1 與 1/2 之間）


def render_he_sat(G1, q):
    pal = np.asarray(lut.palette, np.float32)
    eq = equalize_frame(G1); m = eq > BLACK_T
    idx = np.zeros(eq.shape, np.int64)
    idx[m] = np.round((eq[m].astype(np.float64) - (BLACK_T + 1)) * (len(pal) - 1) / (255 - BLACK_T - 1)).astype(np.int64)
    col = np.rint(pal[np.clip(idx, 0, len(pal) - 1)]).clip(0, 255).astype(np.uint8); col[~m] = 0
    if q and m.any():   # 飽和像素用相機實際的白（真實段 0 反查 ≥250 的像素 BGR 中位數 245,252,245；色盤頂端色經 JPEG 會被推成 221～225）
        thr = float(np.percentile(G1[m], 100.0 - q))
        col[m & (G1 >= thr)] = (245, 252, 245)   # 同值整批一起飽和（相機是超過量程的全部變白、連成一片）；比例可略多於 q
    col = chroma_down_bgr(col, CHROMA)
    ok, buf = cv2.imencode('.jpg', col, [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def render(G, quads):
    s = frame_scale(quads, 61.0)
    G1 = cv2.resize(G, (max(1, int(round(G.shape[1] * s))), max(1, int(round(G.shape[0] * s)))), interpolation=cv2.INTER_AREA) if s < 1.0 else G
    if SATQ:
        q = random.uniform(*SATQ)
        return G1.shape[1] / G.shape[1], G1.shape[0] / G.shape[0], lut.to_gray(render_he_sat(G1, q))
    return G1.shape[1] / G.shape[1], G1.shape[0] / G.shape[0], lut.to_gray(render_he_pseudocolor(G1, lut.palette, 95, 4))


def cands(objs, need):
    c = [j for j, o in enumerate(objs) if o['label'] == 'solar_panel']
    c = [j for j in c if min(np.linalg.norm(box(objs[j])[1] - box(objs[j])[0]), np.linalg.norm(box(objs[j])[2] - box(objs[j])[1])) >= 12]
    return c if len(c) >= need else None


def brighten(img, q, mode, lvl, rng):
    Hh, Ww = img.shape
    msk = np.zeros((Hh, Ww), np.float32); cv2.fillPoly(msk, [np.round(q).astype(np.int32)], 1.0)
    if mode == 'whole':
        med = float(np.median(img[msk > 0])); out = img + (lvl - med) * msk
        return np.clip(np.where(msk > 0, lvl + 0.5 * (out - lvl), img), 0, 250)
    if mode == 'mid':
        return np.clip(img + rng.uniform(10, 30) * msk, 0, 250)
    return img


def field(rng, gh, gw):
    return cv2.resize(np.random.default_rng(rng.randrange(1 << 30)).random((gh, gw)).astype(np.float32), (100 * SC, 60 * SC), interpolation=cv2.INTER_CUBIC)


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def dot(px, py, r):
    return np.exp(-((XX - px) ** 2 + (YY - py) ** 2) / (2 * r * r))


def st_layers(rng):
    narrow = rng.random() < 0.25
    w = rng.uniform(6, 11) if narrow else rng.uniform(19, 22)
    s = rng.uniform(1.8, 3.2) if narrow else rng.uniform(2.2, 4.0)
    left = rng.random() < 0.5
    d = YY if left else (60.0 - YY)
    across = sig(-(d - w) / (0.583 * s))
    full = (not narrow) or rng.random() < 0.3   # 官方 G03 寬條都是整條；只佔一部分的是窄條
    if full:
        x0 = rng.uniform(-8, 0); x1 = rng.uniform(100, 108); L = 100.0
    else:
        L = rng.uniform(50, 90); x0 = rng.uniform(0, 100 - L); x1 = x0 + L
    te = rng.uniform(1.5, 5)
    along = sig((XX - x0) / (0.583 * te)) * sig((x1 - XX) / (0.583 * te))
    var = np.clip(0.85 + 0.3 * field(rng, 3, 10), 0.7, 1.15)
    amp = rng.uniform(50, 90) if narrow else rng.uniform(60, 100)
    pos = amp * across * along * var
    many = rng.random() < 0.55
    n = rng.randint(10, 35) if many else rng.randint(0, 3)
    for _ in range(n):
        px = rng.uniform(max(x0, 0) + 1, min(x1, 100) - 1)
        dd = rng.uniform(0.8, 5.0) if rng.random() < 0.6 else rng.uniform(0.8, max(0.85 * w, 1.0)); py = dd if left else 60.0 - dd
        pos = pos + rng.uniform(25, 60) * dot(px, py, rng.uniform(1.0, 1.8))
    a = rng.uniform(7.5, 20); b = rng.uniform(3.5, 6.5)
    if rng.random() < 0.6:
        yc = rng.uniform(0.6 * b, 12.0); yc = yc if rng.random() < 0.5 else 60.0 - yc
    else:
        yc = rng.uniform(b, 60 - b)
    xc = rng.uniform(a, 100 - a); ang = math.radians(rng.uniform(-20, 20))
    dx, dy = XX - xc, YY - yc
    r1 = dx * math.cos(ang) + dy * math.sin(ang); r2 = -dx * math.sin(ang) + dy * math.cos(ang)
    amp2 = rng.uniform(60, 100) if rng.random() < 0.7 else rng.uniform(15, 35)
    neg = amp2 * np.exp(-((r1 / a) ** 2 + (r2 / b) ** 2) * 1.4) * np.clip(0.8 + 0.4 * field(rng, 5, 8), 0.6, 1.2)
    meta = {'narrow': narrow, 'left': left, 'L': round(L, 1), 'amp': round(amp, 1), 'n_speck': n, 'amp_neg': round(amp2, 1)}
    return pos, neg, max(amp + 25, amp2), meta



def oval_neg(rng):
    a = rng.uniform(7.5, 20); b = rng.uniform(3.5, 6.5)
    if rng.random() < 0.6:
        yc = rng.uniform(0.6 * b, 12.0); yc = yc if rng.random() < 0.5 else 60.0 - yc
    else:
        yc = rng.uniform(b, 60 - b)
    xc = rng.uniform(a, 100 - a); ang = math.radians(rng.uniform(-20, 20))
    dx, dy = XX - xc, YY - yc
    r1 = dx * math.cos(ang) + dy * math.sin(ang); r2 = -dx * math.sin(ang) + dy * math.cos(ang)
    amp2 = rng.uniform(60, 100) if rng.random() < 0.7 else rng.uniform(15, 35)
    return amp2 * np.exp(-((r1 / a) ** 2 + (r2 / b) ** 2) * 1.4) * np.clip(0.8 + 0.4 * field(rng, 5, 8), 0.6, 1.2), amp2


def sp_layers(rng):
    """白斑型側邊長條：整片亮板子上、沿邊一塊塊不連續的白斑。"""
    left = rng.random() < 0.5
    d = YY if left else (60.0 - YY)
    w = rng.uniform(12, 22); s = rng.uniform(2.0, 4.0)
    across = sig(-(d - w) / (0.583 * s))
    base = rng.uniform(10, 35) * across * np.clip(0.8 + 0.4 * field(rng, 3, 10), 0.6, 1.2)
    patches = np.zeros_like(XX)
    n = rng.randint(6, 14)
    for xc in sorted(rng.uniform(2, 98) for _ in range(n)):
        dd = rng.uniform(1.0, max(0.7 * w, 2.0)) if rng.random() < 0.75 else rng.uniform(1.0, w)
        yc = dd if left else 60.0 - dd
        a = rng.uniform(6.0, 18.0); b = rng.uniform(3.0, 7.0); ang = math.radians(rng.uniform(-20, 20))
        dx, dy = XX - xc, YY - yc
        r1 = dx * math.cos(ang) + dy * math.sin(ang); r2 = -dx * math.sin(ang) + dy * math.cos(ang)
        blob = np.exp(-((r1 / a) ** 2 + (r2 / b) ** 2) * 2.0)
        blob = np.clip(((blob + 0.35 * (field(rng, 12, 20) - 0.5)) - 0.45) * 8.0, 0, 1)   # 硬邊、不規則、內部整塊＝1（飽和成平的白，不留灰暈）
        patches = np.maximum(patches, blob * rng.uniform(0.6, 1.0))
    amp = rng.uniform(60, 110)
    neg, amp2 = oval_neg(rng)
    meta = {'left': left, 'n_patch': n, 'amp': round(amp, 1), 'amp_neg': round(amp2, 1)}
    # 白斑幅度在 make_pair 依影格亮度補足（成像後要是白的），這裡回傳單位白斑與其餘部分
    return (patches, amp, base), neg, amp2, meta   # 白斑一律推到飽和，不用壓低板子亮度留空間（只為橢圓負例留）

def rc(u, h):
    """沿邊的權重：中間 1、往兩端遞減、超過 h 為 0（轉角沒有框）。"""
    return np.where(np.abs(u) < h, 0.5 * (1 + np.cos(np.pi * u / max(h, 1e-6))), 0.0)


def sq_layers(rng):
    while True:
        cx, cy = rng.randrange(10), rng.randrange(6)
        if not (cx in (0, 9) and cy in (2, 3)):
            break
    side = 10 * rng.uniform(0.9, 1.4)
    xc = cx * 10 + 5 + rng.uniform(-5, 5); yc = cy * 10 + 5 + rng.uniform(-5, 5)
    xc = min(max(xc, side / 2 + 1.5), 100 - side / 2 - 1.5); yc = min(max(yc, side / 2 + 1.5), 60 - side / 2 - 1.5)
    x0, x1, y0, y1 = xc - side / 2, xc + side / 2, yc - side / 2, yc + side / 2
    e = 0.35
    core = sig((XX - x0) / e) * sig((x1 - XX) / e) * sig((YY - y0) / e) * sig((y1 - YY) / e)
    core = core * np.clip(0.75 + 0.5 * field(rng, 12, 20), 0.5, 1.25)
    spk = np.zeros_like(XX); dspk = np.zeros_like(XX)
    for _ in range(rng.choice([0, 1, 2, 3, 4])):
        spk = np.maximum(spk, dot(rng.uniform(x0 + 1, x1 - 1), rng.uniform(y0 + 1, y1 - 1), rng.uniform(0.6, 1.1)))
    if rng.random() < 0.85:
        for _ in range(rng.choice([1, 2, 3, 4])):
            dspk = np.maximum(dspk, dot(rng.uniform(x0 + 1, x1 - 1), rng.uniform(y0 + 1, y1 - 1), rng.uniform(0.6, 2.0)))
    k = rng.choices([1, 2, 3], [0.35, 0.40, 0.25])[0]
    sides = rng.sample([0, 1, 2, 3], k)   # 0：x0 側、1：y0 側、2：x1 側、3：y1 側
    fr = np.zeros_like(XX)
    for sd in sides:
        t = rng.uniform(1.8, 2.8); gap = rng.uniform(0.0, 0.6); h = 0.5 * side * rng.uniform(0.8, 1.05); dep = rng.uniform(0.7, 1.0)
        if sd == 0:
            band = sig((XX - (x0 - gap - t)) / 0.3) * sig(((x0 - gap) - XX) / 0.3) * rc(YY - yc, h)
        elif sd == 2:
            band = sig((XX - (x1 + gap)) / 0.3) * sig(((x1 + gap + t) - XX) / 0.3) * rc(YY - yc, h)
        elif sd == 1:
            band = sig((YY - (y0 - gap - t)) / 0.3) * sig(((y0 - gap) - YY) / 0.3) * rc(XX - xc, h)
        else:
            band = sig((YY - (y1 + gap)) / 0.3) * sig(((y1 + gap + t) - YY) / 0.3) * rc(XX - xc, h)
        fr = np.maximum(fr, band * dep)
    fr = fr * np.clip(0.6 + 0.6 * field(rng, 6, 10), 0.5, 1.2)
    halo = np.zeros_like(XX)
    if rng.random() < 0.5:
        ddx = np.maximum(np.maximum(x0 - 3 - XX, XX - x1 - 3), 0); ddy = np.maximum(np.maximum(y0 - 3 - YY, YY - y1 - 3), 0)
        halo = np.exp(-(ddx ** 2 + ddy ** 2) / (2 * rng.uniform(4, 9) ** 2)) * np.clip(0.5 + 0.8 * field(rng, 5, 8), 0.2, 1.3)
        halo = halo * (1 - np.clip(core + 3 * fr, 0, 1))
    A = {'core': rng.uniform(40, 80), 'spk': rng.uniform(15, 40), 'dspk': rng.uniform(10, 30), 'halo': rng.uniform(5, 15), 'ring': rng.uniform(90, 160) if VARIANT == 'sq2' else rng.uniform(60, 130)}
    rest = A['spk'] * spk - A['dspk'] * dspk + A['halo'] * halo - A['ring'] * fr
    if VARIANT == 'sq2':
        u = rng.random()
        if u < 1 / 3:
            neg = (core, A['core'], A['spk'] * spk - A['dspk'] * dspk + A['halo'] * halo)   # 沒框的亮方塊（只少冷框）
        elif u < 2 / 3:
            neg = -A['ring'] * fr
        else:
            neg = np.zeros_like(XX)
    else:
        neg = -A['ring'] * fr if rng.random() < 0.5 else np.zeros_like(XX)
    meta = {'k_sides': k, 'side_cells': round(side / 10, 2), 'core': round(A['core'], 1), 'ring': round(A['ring'], 1)}
    # 亮心幅度在 make_pair 依影格亮度補足（保證排到畫面最熱的那群），這裡回傳單位亮心與其餘部分
    return (core, A['core'], rest), neg, A['core'] + A['spk'] + 5, meta


MODES = {'sq2': (['whole', 'none'], [0.85, 0.15]), 'sq': (['whole', 'none'], [0.85, 0.15]), 'st': (['whole', 'none'], [0.2, 0.8]), 'sp': (['whole', 'none'], [0.8, 0.2])}[VARIANT]   # 11/28：拿掉 mid（等化把板內溫差放大成大塊）


def make_pair(rng, k, diag=False):
    objs = gt[k]; cand = cands(objs, 2)
    if cand is None:
        return None
    jp, jn = rng.sample(cand, 2); quads = [box(o) for o in objs]
    mode = rng.choices(*MODES)[0]
    g0 = cv2.imread(str(tr / 'IR' / 'image' / pathlib.Path(k).name), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    g_orig = g0.copy()
    Lp, Ln, need, meta = {'sq': sq_layers, 'sq2': sq_layers, 'st': st_layers, 'sp': sp_layers}[VARIANT](rng)
    lvl = min(250.0, float(np.percentile(g0, rng.uniform(80, 92))) + rng.uniform(0, 4), 250.0 - need)   # 整片亮放在第 80～92 百分位，留空間給圖案
    if mode == 'none':   # 原亮度只用在本身不在畫面最熱一端的板子（否則圖案頂到 255、等化後看不見），其餘改整片亮
        p88 = float(np.percentile(g0, 88))
        for j in (jp, jn):
            mk = np.zeros(g0.shape, np.float32); cv2.fillPoly(mk, [np.round(quads[j]).astype(np.int32)], 1.0)
            if float(np.median(g0[mk > 0])) > p88:
                mode = 'whole'
                break
    for j in (jp, jn):
        g0 = brighten(g0, quads[j], mode, lvl, random.Random(rng.randrange(1 << 30)))
    g_br = g0.copy()
    if VARIANT == 'sp':
        pu, a_p, base_l = Lp
        mk = np.zeros(g0.shape, np.float32); cv2.fillPoly(mk, [np.round(quads[jp]).astype(np.int32)], 1.0)
        m = float(np.median(g0[mk > 0])); target = float(np.percentile(g0, rng.uniform(99.5, 99.9)))
        a_eff = float(max(a_p, target - m + 10, 330 - m))   # 遠超飽和：連抗鋸齒與縮小平均後的邊緣也 ≥255，白斑整塊變白   # 白斑內部在原始影像就飽和（平的一塊），成像＋JPEG 後才會是 254 的白（11/28 查到小塊次頂端會被壓縮推成 221～225）
        meta['patch_eff'] = round(a_eff, 1)
        Lp = base_l + a_eff * pu
    if VARIANT == 'sq2' and isinstance(Ln, tuple):
        cu_n, ac_n, rest_n = Ln
        mk = np.zeros(g0.shape, np.float32); cv2.fillPoly(mk, [np.round(quads[jn]).astype(np.int32)], 1.0)
        mn = float(np.median(g0[mk > 0])); tn = float(np.percentile(g0, rng.uniform(99.0, 99.8)))
        Ln = float(np.clip(max(ac_n, tn - mn + 5), ac_n, max(ac_n, 245 - mn))) * cu_n + rest_n
    if VARIANT in ('sq', 'sq2'):
        core_u, a_core, rest = Lp
        mk = np.zeros(g0.shape, np.float32); cv2.fillPoly(mk, [np.round(quads[jp]).astype(np.int32)], 1.0)
        m = float(np.median(g0[mk > 0])); target = float(np.percentile(g0, rng.uniform(99.0, 99.8)))
        a_eff = float(np.clip(max(a_core, target - m + 5), a_core, max(a_core, 245 - m)))
        meta['core_eff'] = round(a_eff, 1)
        Lp = a_eff * core_u + rest
    G = np.clip(g0 + warp_layer(Lp, quads[jp], g0.shape) + warp_layer(Ln, quads[jn], g0.shape), 0, 255).astype(np.uint8)
    sx, sy, G61 = render(G, quads)
    meta['mode'] = mode
    extra = {}
    if diag:
        extra = {'G61_bg': render(np.clip(g_orig, 0, 255).astype(np.uint8), quads)[2], 'G61_br': render(np.clip(g_br, 0, 255).astype(np.uint8), quads)[2]}
    return dict(k=k, jp=jp, jn=jn, G=G, G61=G61, quads=quads, sx=sx, sy=sy, meta=meta, **extra)


def measure(g):
    g = g.astype(np.float32)
    inner = g[6:H - 6, 4:W - 4]; base = float(np.median(inner))
    P = g[13:115, :].mean(0) - base
    P[:3] = P[3]; P[-3:] = P[-4]
    Ps = np.convolve(P, np.ones(3) / 3, mode='same')
    xp = int(np.argmax(Ps[3:W - 3])) + 3; A = float(Ps[xp])
    if A < 3:
        return None
    lo = xp
    while lo > 0 and Ps[lo - 1] >= A / 2:
        lo -= 1
    hi = xp
    while hi < W - 1 and Ps[hi + 1] >= A / 2:
        hi += 1
    c = (lo + hi) / 2; flip = c > W / 2
    R = g[:, lo:hi + 1].mean(1) - base
    R = np.convolve(R, np.ones(5) / 5, mode='same')
    lenfrac = float(np.mean(R[4:H - 4] >= A / 2))
    seg = Ps[:xp + 1][::-1] if flip else Ps[xp:]
    i90 = next((i for i, v in enumerate(seg) if v < 0.9 * A), len(seg)); i10 = next((i for i, v in enumerate(seg) if v < 0.1 * A), len(seg))
    sub = g[4:H - 4, max(lo - 2, 0):min(hi + 3, W)]
    med = cv2.medianBlur(np.clip(sub, 0, 255).astype(np.uint8), 9).astype(np.float32)
    mx = cv2.dilate(sub, np.ones((3, 3), np.uint8))
    pk = (sub >= mx) & (sub - med >= 15)
    n, lab = cv2.connectedComponents(pk.astype(np.uint8))
    prof = (Ps / A)[::-1] if flip else Ps / A
    return {'A': A, 'w_cells': (hi - lo + 1) / CW, 'fall_px': i10 - i90, 'lenfrac': lenfrac, 'n_speck': n - 1, 'prof': prof[::4]}


def tile(a, txt, z=2):
    t = cv2.cvtColor(cv2.resize(np.asarray(a), (W * z, H * z), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
    for j in range(1, 6):
        cv2.line(t, (int(j * CW * z), 0), (int(j * CW * z), H * z - 1), (0, 140, 255), 1)
    for j in range(1, 10):
        cv2.line(t, (0, int(j * CH * z)), (W * z - 1, int(j * CH * z)), (0, 140, 255), 1)
    cv2.rectangle(t, (0, 0), (t.shape[1], 12), (0, 0, 0), -1)
    cv2.putText(t, txt, (2, 9), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def summ(ms, keys=('A', 'w_cells', 'fall_px', 'lenfrac', 'n_speck')):
    ms = [m for m in ms if m]
    o = {'n': len(ms)}
    for kk in keys:
        v = np.array([m[kk] for m in ms], float)
        o[kk] = [round(float(np.percentile(v, q)), 2) for q in (10, 50, 90)]
    o['mean_prof'] = [round(float(x), 2) for x in np.mean([m['prof'] for m in ms], 0)]
    return o


if MODE == 'preview' and VARIANT == 'sp':
    def white_stats(g):
        g = np.asarray(g).astype(np.uint8); third = W // 3
        L, R = g[6:H - 6, 3:3 + third], g[6:H - 6, W - 3 - third:W - 3]
        side = L if (L >= 240).sum() >= (R >= 240).sum() else R
        n, lab, st_, _ = cv2.connectedComponentsWithStats((side >= 240).astype(np.uint8))
        areas = [int(st_[j, cv2.CC_STAT_AREA]) for j in range(1, n) if st_[j, cv2.CC_STAT_AREA] >= 3]
        return len(areas), float(sum(areas)) / side.size
    def header(text, width):
        img = np.zeros((30, width, 3), np.uint8)
        try:
            from PIL import Image, ImageDraw, ImageFont
            font = ImageFont.truetype(r'C:\\Windows\\Fonts\\msjh.ttc', 20)
            im = Image.fromarray(img); ImageDraw.Draw(im).text((6, 3), text, font=font, fill=(255, 255, 255)); return np.asarray(im)
        except Exception:
            cv2.putText(img, text.encode('ascii', 'replace').decode(), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA); return img
    man0 = {}
    for r in csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8')):
        man0[(stem(r['key']), int(r['obj']))] = int(r['idx'])
    arr0 = np.load(ROOT / 'runs/submit/v5c/crops_ir/crops_IR.npy', mmap_mode='r')
    real = [np.asarray(arr0[man0[(k.split('|')[0], int(k.split('|')[1]))], 0]) for k in REALK['sp_real']]
    rng = random.Random(20261133); order = frames[:]; rng.shuffle(order)
    syn = []; fi = 0
    while len(syn) < 40:
        p = make_pair(rng, order[fi]); fi += 1
        if p is None:
            continue
        syn.append(warp_module(p['G61'], p['quads'][p['jp']] * np.array([p['sx'], p['sy']], np.float32), 80, 128))
    rs = [white_stats(g) for g in real]; ss = [white_stats(g) for g in syn]
    fr = []
    for k in order[:40]:
        g0 = cv2.imread(str(tr / 'IR' / 'image' / pathlib.Path(k).name), cv2.IMREAD_GRAYSCALE)
        sx_, sy_, gg = render(g0, [box(o) for o in gt[k]]); mm = gg > 20
        fr.append(float((gg[mm] >= 250).mean()) * 100)
    def tl(a, txt):
        return tile(a, txt)
    blocks = []
    for title, ims, lab in (('上區：你認定的真長條（78 號下區，段 0 部署切片）', real[:12], 'REAL'), ('下區：新合成的白斑型長條正例（段 0 尺度、模型輸入）', syn[:12], 'SYN')):
        ts = [tl(g, lab) for g in ims]
        Wl = 6 * (ts[0].shape[1] + 4); blocks.append(header(title, Wl))
        for j in range(0, len(ts), 6):
            line = []
            for tt in ts[j:j + 6]:
                line += [tt, np.full((tt.shape[0], 4, 3), 255, np.uint8)]
            line = np.concatenate(line, 1); blocks.append(np.pad(line, ((0, 0), (0, Wl - line.shape[1]), (0, 0))))
        blocks.append(np.full((10, Wl, 3), 60, np.uint8))
    ok, buf = cv2.imencode('.jpg', np.concatenate(blocks, 0), [cv2.IMWRITE_JPEG_QUALITY, 92])
    q = lambda v: [round(float(np.percentile(v, x)), 3) for x in (25, 50, 75)]  # noqa: E731
    print(json.dumps({'frame_pct_ge250_p10_50_90': [round(float(np.percentile(fr, x)), 3) for x in (10, 50, 90)], 'real_blobs_q': q([a for a, b in rs]), 'real_area_q': q([b for a, b in rs]), 'syn_blobs_q': q([a for a, b in ss]), 'syn_area_q': q([b for a, b in ss]),
                      'sheet': base64.b64encode(buf.tobytes()).decode()}))
    sys.exit(0)
if MODE == 'preview':
    rng = random.Random(20261128 if VARIANT == 'sq' else 20261129)
    order = frames[:]; rng.shuffle(order)
    pos_t, neg_t, nat_t, mpos, mneg, metas = [], [], [], [], [], []
    dg = {'bgP': [], 'brP': [], 'fiP': [], 'bgN': [], 'brN': [], 'fiN': []}
    fi = 0
    NPRE = 80 if VARIANT == 'st' else 24
    while len(mpos) < NPRE:
        p = make_pair(rng, order[fi], diag=len(dg['bgP']) < 8); fi += 1
        if p is None:
            continue
        cp = warp_module(p['G61'], p['quads'][p['jp']] * np.array([p['sx'], p['sy']], np.float32), 80, 128)
        cn = warp_module(p['G61'], p['quads'][p['jn']] * np.array([p['sx'], p['sy']], np.float32), 80, 128)
        mpos.append(measure(cp)); mneg.append(measure(cn)); metas.append(p['meta'])
        if 'G61_bg' in p:
            s2 = np.array([p['sx'], p['sy']], np.float32); qp1, qn1 = p['quads'][p['jp']] * s2, p['quads'][p['jn']] * s2; md = p['meta']['mode']
            dg['bgP'].append(tile(warp_module(p['G61_bg'], qp1, 80, 128), 'P1 background only')); dg['brP'].append(tile(warp_module(p['G61_br'], qp1, 80, 128), f'P2 brightened ({md})'))
            dg['fiP'].append(tile(cp, 'P3 brightened + pattern')); dg['bgN'].append(tile(warp_module(p['G61_bg'], qn1, 80, 128), 'N1 background only'))
            dg['brN'].append(tile(warp_module(p['G61_br'], qn1, 80, 128), f'N2 brightened ({md})')); dg['fiN'].append(tile(cn, 'N3 brightened + pattern'))
        if len(pos_t) < 16:
            mt = p['meta']
            lab = (f"POS {mt['mode']} {'nar' if mt.get('narrow') else 'wide'} L{mt.get('L')} sp{mt.get('n_speck')}" if VARIANT == 'st'
                   else f"POS {mt['mode']} k{mt['k_sides']} {mt['side_cells']}c core{mt['core_eff']:.0f} ring{mt['ring']:.0f}")
            pos_t.append(tile(cp, lab)); neg_t.append(tile(cn, f"NEG {mt['mode']}"))
            if len(nat_t) < 8:
                nat_t.append(tile(warp_module(p['G'], p['quads'][p['jp']], 80, 128), 'native POS (raw drawing)'))
    man0 = {}
    for r in csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8')):
        man0[(stem(r['key']), int(r['obj']))] = int(r['idx'])
    arr0 = np.load(ROOT / 'runs/submit/v5c/crops_ir/crops_IR.npy', mmap_mode='r')
    mrect = {(r['frame'], int(r['obj'])): int(r['idx']) for r in csv.DictReader(open(ROOT / 'data/derived/crops_rect/manifest_IR.csv', encoding='utf-8'))}
    s61c = np.load(ROOT / 'data/derived/crops_rect_simhe_s61/crops_IR.npy', mmap_mode='r')
    if VARIANT in ('sq', 'sq2'):
        real_t = [tile(arr0[man0[(k.split('|')[0], int(k.split('|')[1]))], 0], f'REAL seg0 {k}') for k in REALK['sq'][:8]]
        blocks_def = [('REAL seg-0 framed squares (model input)', real_t), ('SYNTHETIC POSITIVES (s61 = model input)', pos_t),
                      ('SYNTHETIC NEGATIVES (paired, same frame, same brightening)', neg_t), ('same positives at native resolution (raw drawing)', nat_t)]
    else:
        real_t = [tile(s61c[mrect[(f, int(o))], 0], f'OFFICIAL s61 {f}#{o}') for f, o in REALK['st_off'][:8]]
        seg_t = [tile(arr0[man0[(k.split('|')[0], int(k.split('|')[1]))], 0], f'seg0 elongated {k}') for k in REALK['st_seg0'][:8]]
        blocks_def = [('OFFICIAL strips at s61 (6 G03 wide + 2 G01/G02 narrow)', real_t), ('SYNTHETIC STRIP POSITIVES (s61 = model input)', pos_t),
                      ('SYNTHETIC OVAL NEGATIVES (paired, same frame)', neg_t), ('same positives at native resolution (raw drawing)', nat_t),
                      ('seg-0 elongated flags (reference, unlabeled)', seg_t)]
    cons_t, cons_d = [], []
    if VARIANT == 'st':
        for k in order[:60]:
            if len(cons_t) >= 16:
                break
            objs = gt[k]; cand = cands(objs, 1)
            if cand is None:
                continue
            j = cand[0]; key = (stem(k), 2 * j)
            if key not in mrect:
                continue
            quads = [box(o) for o in objs]
            g0 = cv2.imread(str(tr / 'IR' / 'image' / pathlib.Path(k).name), cv2.IMREAD_GRAYSCALE)
            sx, sy, G61 = render(g0, quads)
            mine = warp_module(G61, quads[j] * np.array([sx, sy], np.float32), 80, 128); off = np.asarray(s61c[mrect[key], 0])
            cons_d.append(float(np.mean(np.abs(mine.astype(np.float32) - off.astype(np.float32)))))
            cons_t += [tile(off, f'TRAIN s61 crop {key[0]}#{key[1]}'), tile(mine, f'my render, MAD {cons_d[-1]:.1f}')]
        blocks_def.append(('BACKGROUND CHECK: existing training s61 crop | my render of the same module (pairs)', cons_t))
    blocks_def = blocks_def + [('DIAG positive module: 1 background only', dg['bgP']), ('DIAG positive module: 2 after brightening only', dg['brP']),
                               ('DIAG positive module: 3 brightening + pattern (final)', dg['fiP']), ('DIAG negative module: 1 background only', dg['bgN']),
                               ('DIAG negative module: 2 after brightening only', dg['brN']), ('DIAG negative module: 3 brightening + pattern (final)', dg['fiN'])]
    blocks = []
    for title, ts in blocks_def:
        Wl = 8 * (ts[0].shape[1] + 4)
        hdr = np.zeros((16, Wl, 3), np.uint8); cv2.putText(hdr, title, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA); blocks.append(hdr)
        for j in range(0, len(ts), 8):
            row = ts[j:j + 8]
            line = []
            for t in row:
                line += [t, np.full((t.shape[0], 4, 3), 255, np.uint8)]
            line = np.concatenate(line, 1)
            blocks.append(np.pad(line, ((0, 0), (0, Wl - line.shape[1]), (0, 0))))
    ok, buf = cv2.imencode('.jpg', np.concatenate(blocks, 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
    out = {'variant': VARIANT, 'n_pairs': len(mpos), 'sec': round(time.time() - t0)}
    if VARIANT == 'st':
        wide = [m for m, mt in zip(mpos, metas) if not mt['narrow']]
        out['syn_pos_wide'] = summ(wide); out['syn_pos_narrow'] = summ([m for m, mt in zip(mpos, metas) if mt['narrow']])
        out['syn_neg'] = summ(mneg)
        offm = [measure(s61c[mrect[(f, int(o))], 0]) for f, o in REALK['st_off_all']]
        out['official_side'] = summ(offm)
        out['official_G03_wide'] = summ([measure(s61c[mrect[(f, int(o))], 0]) for f, o in REALK['st_g03']])
        out['official_narrow'] = summ([measure(s61c[mrect[(f, int(o))], 0]) for f, o in REALK['st_nar']])
    out['bg_check_MAD'] = [round(x, 1) for x in cons_d]
    out['sheet'] = base64.b64encode(buf.tobytes()).decode()
    print(json.dumps(out))
    sys.exit(0)


def emit(nat, s61, rows_nat, rows_61, i, G, G61, q, sx, sy, k, j, kind, frame_prefix):
    q1 = q * np.array([sx, sy], np.float32)
    nat[i, 0] = warp_module(G, q, 80, 128); nat[i, 1] = context_crop(G, q, 80, 128)[0]
    s61[i, 0] = warp_module(G61, q1, 80, 128); s61[i, 1] = context_crop(G61, q1, 80, 128)[0]
    lab = 'hotspot' if kind.startswith('pos') else 'solar_panel'
    for rows, gg, qq in ((rows_nat, G, q), (rows_61, G61, q1)):
        rt, rp_, rm = relative_temperature(gg, qq)
        rows.append({'idx': i, 'key': f'synth/{stem(k)}/{j}/{kind}', 'frame': f'{frame_prefix}{i}', 'group': 'EXT', 'obj': 0, 'label': lab, 'cat': '',
                     'eo_crack_count': 0, 'rel_mean': f'{rt:.2f}', 'rel_p95': f'{rp_:.2f}', 'intra_max': f'{rm:.2f}', 'quad': ''})


def merge2(OUT, src_dir, parts, name, drop=None):
    d = OUT / name; d.mkdir(exist_ok=True)
    src = np.load(str(src_dir / 'crops_IR.npy'), mmap_mode='r')
    rows = list(csv.DictReader(open(src_dir / 'manifest_IR.csv', encoding='utf-8')))
    assert [int(r['idx']) for r in rows] == list(range(len(src))), 'source manifest idx not 0..n-1'
    keep = [i for i, r in enumerate(rows) if not (drop and drop(r))]
    tot = len(keep) + sum(n for _, _, n in parts)
    out = np.lib.format.open_memmap(str(d / 'crops_IR.npy'), mode='w+', dtype=np.uint8, shape=(tot,) + src.shape[1:])
    for a in range(0, len(keep), 4000):
        idx = keep[a:a + 4000]; out[a:a + len(idx)] = src[idx]
    fields = list(rows[0].keys())
    with open(d / 'manifest_IR.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for ni, i in enumerate(keep):
            rr = dict(rows[i]); rr['idx'] = ni; w.writerow(rr)
        off = len(keep)
        for arr, srows, n in parts:
            out[off:off + n] = arr[:n]
            for r in srows[:n]:
                rr = dict(r); rr['idx'] = off + int(r['idx']); w.writerow({c: rr.get(c, '') for c in fields})
            off += n
    out.flush()
    assert off == tot
    return {'dir': str(d), 'n': tot, 'dropped': len(rows) - len(keep), 'pos': sum(1 for i in keep if rows[i]['label'] == 'hotspot')}


if MODE == 'full':
    OUT = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
    VTAG = {'st': '2gst', 'sq': '2gsq', 'sp': '2gsp', 'sq2': '2gsq2'}[VARIANT]
    rng = random.Random({'st': 20261130, 'sq': 20261131, 'sp': 20261132, 'sq2': 20261134}[VARIANT])
    NP = 1500 * 2
    natP = np.lib.format.open_memmap(str(OUT / f'synth{VTAG}_pair_native.npy'), mode='w+', dtype=np.uint8, shape=(NP, 2, 128, 80))
    s61P = np.lib.format.open_memmap(str(OUT / f'synth{VTAG}_pair_s61.npy'), mode='w+', dtype=np.uint8, shape=(NP, 2, 128, 80))
    rnP, r6P = [], []
    order = frames[:]; rng.shuffle(order)
    i = 0; fi = 0; modes = {}; narrow = 0
    while i < NP:
        k = order[fi % len(order)]; fi += 1
        p = make_pair(rng, k)
        if p is None:
            continue
        emit(natP, s61P, rnP, r6P, i, p['G'], p['G61'], p['quads'][p['jp']], p['sx'], p['sy'], k, p['jp'], f'pos_{VARIANT}', f'synth{VTAG}_'); i += 1
        emit(natP, s61P, rnP, r6P, i, p['G'], p['G61'], p['quads'][p['jn']], p['sx'], p['sy'], k, p['jn'], f'neg_{VARIANT}', f'synth{VTAG}_'); i += 1
        modes[p['meta']['mode']] = modes.get(p['meta']['mode'], 0) + 1; narrow += int(bool(p['meta'].get('narrow')))
        if (i // 2) % 250 == 0:
            print('pairs', i // 2, round(time.time() - t0), 's', file=sys.stderr, flush=True)
    natP.flush(); s61P.flush()
    if VARIANT in ('sq', 'sq2'):
        paths = {'native': merge2(OUT, OUT / 'merged2bi_native', [(natP, rnP, NP)], f'merged{VTAG}_native'),
                 'sim': merge2(OUT, OUT / 'merged2bi_s61', [(s61P, r6P, NP)], f'merged{VTAG}_s61')}
    else:
        drop = lambda r: '/pos_substring' in r['key']  # noqa: E731
        paths = {'native': merge2(OUT, OUT / 'merged2f_native', [(natP, rnP, NP)], f'merged{VTAG}_native', drop),
                 'sim': merge2(OUT, OUT / 'merged2f_s61', [(s61P, r6P, NP)], f'merged{VTAG}_s61', drop)}
    print('SYNTH2G ' + json.dumps({'variant': VARIANT, 'pairs': NP // 2, 'modes': modes, 'narrow': narrow, 'paths': paths, 'sec': round(time.time() - t0)}), flush=True)
    (OUT / f'DONE_SYNTH_{VTAG}').write_text('ok', encoding='utf-8')
