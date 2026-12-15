# 新版段 0 成像（11/29 晚；照真實段 0 沒旗標模組校準，experiments.md 11/29 20:55 節之後的格點）：
#   比舊流程（整張 INTER_AREA 縮到模組長邊 61 → 等化 → 色盤 → 色度 1/4 → JPEG q95 → 反查 → 切片 → σ1.3 模糊）改了五件事：
#   1. 不模糊（舊的 σ1.3 把細紋理磨掉一半）。
#   2. 原始解析度上每片板子沿短邊加線性漸層，幅度 U(−GRAD, GRAD)（真實段 0 常一側較亮）。
#   3. 等化後把最熱的 U(0, SATP)% 像素設成 255（頂到白；真實段 0 有飽和白斑，舊流程從不出現）。
#   4. 反查灰階後（段 0 尺度、切片前）在板子上加逐像素雜訊 σ＝PNOISE。
#   5. 切片的框往中心縮 SHRINK（舊的標註外接矩形包到板子之間的縫與鋁框，切片外圈一圈暗邊；段 0 部署切片沒有）。
# 用法：G61, sx, sy = img_v2(G_raw_uint8, quads, rng)；切片用 shrink_q(q * [sx, sy])。rng 用獨立的 random.Random，不動產生程式自己的亂數序列。
GRAD, SATP, PNOISE, SHRINK = 60.0, 8.0, 6.0, 0.03
from spkit.data.ironbow import equalize_frame, chroma_down_bgr, BLACK_T  # noqa: E402


def shrink_q(q1):
    cc = q1.mean(axis=0)
    return (cc + (q1 - cc) * (1 - SHRINK)).astype(np.float32)


def img_v2(G, quads, rng):
    g = G.astype(np.float32)
    m0 = G > 8
    if GRAD > 0:
        for q in quads:
            mk = np.zeros(G.shape, np.uint8); cv2.fillPoly(mk, [np.round(q).astype(np.int32)], 1)
            d01, d12 = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1])
            u = (q[2] - q[1]) if d01 >= d12 else (q[1] - q[0]); short = min(d01, d12); u = u / max(np.linalg.norm(u), 1e-6)
            c = q.mean(axis=0); ys, xs = np.nonzero(mk & m0)
            if len(ys):
                t = ((xs - c[0]) * u[0] + (ys - c[1]) * u[1]) / max(short, 1e-6)
                g[ys, xs] += rng.uniform(-GRAD, GRAD) * t
    g = np.where(m0, np.clip(g, 9, 255), 0.0)
    s = frame_scale(quads, 61.0)
    H0, W0 = G.shape
    if s < 1.0:
        nw, nh = max(1, int(round(W0 * s))), max(1, int(round(H0 * s)))
        g = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        nw, nh = W0, H0
    sx, sy = nw / W0, nh / H0
    G8 = np.clip(np.rint(g), 0, 255).astype(np.uint8)
    pal = np.asarray(lut.palette, np.float32)
    eq = equalize_frame(G8)
    m = eq > BLACK_T
    if SATP > 0 and m.any():
        sp = rng.uniform(0, SATP); thr = np.percentile(eq[m], 100 - sp)
        eq = eq.copy(); eq[m & (eq >= thr)] = 255
    idx = np.zeros(eq.shape, np.int64)
    idx[m] = np.round((eq[m].astype(np.float64) - (BLACK_T + 1)) * (len(pal) - 1) / (255 - BLACK_T - 1)).astype(np.int64)
    col = np.rint(pal[np.clip(idx, 0, len(pal) - 1)]).clip(0, 255).astype(np.uint8)
    col[~m] = 0
    col = chroma_down_bgr(col, 4)
    ok, buf = cv2.imencode('.jpg', col, [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    G61 = lut.to_gray(cv2.imdecode(buf, cv2.IMREAD_COLOR))
    if PNOISE > 0:
        mm = G61 > 8
        nz = np.random.default_rng(rng.randrange(1 << 30)).normal(0, PNOISE, G61.shape)
        G61 = np.where(mm, np.clip(np.rint(G61.astype(np.float32) + nz), 9, 255), G61).astype(np.uint8)
    return G61, sx, sy
