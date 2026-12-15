# 經 stdin 送到 5090（只讀、CPU）：在段 0 尺度的模擬切片上加「銳化（unsharp mask）」的校準（11/28）。
# 不用標籤的目標（真實段 0 沒旗標模組 對 模擬的正常模組）：暗環分數的分布（中位／p90／p99）、模組內部高頻／中頻能量比的中位。
# 看結果用的讀數（用訓練集官方標籤）：G01＋G02 官方熱點在各參數下的暗環分數分布、熱點對正常的 AUC。
# 銳化：out＝g＋a·(g−Gσ(g))，在灰階切片上做、截到 9～254、黑（≤8）不動。參數格點 σ∈{1.0,1.5,2.0,2.5}、a∈{0,0.5,1.0,1.5,2.0}；另加先模糊 σb∈{0,0.7}。
import csv, json, pathlib, random, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
FLAG = set(json.loads(r"""__FLAG__""")); SEG0 = set(json.loads(r"""__SEG0__"""))
H, W = 128, 80


def ring_score(g):
    g = g.astype(np.float64)
    ii = np.zeros((H + 1, W + 1)); ii[1:, 1:] = g.cumsum(0).cumsum(1)
    best = -1e9
    for s in (7, 9, 11, 13, 15, 17):
        for t in (2, 3):
            if s - 2 * t < 3:
                continue
            o = s + 2 * t; m = 2
            ys = np.arange(m, H - o - m + 1); xs = np.arange(m, W - o - m + 1)
            Y, X = np.meshgrid(ys, xs, indexing='ij')
            box = lambda y0, x0, n: ii[y0 + n, x0 + n] - ii[y0, x0 + n] - ii[y0 + n, x0] + ii[y0, x0]  # noqa: E731
            so, ss, si = box(Y, X, o), box(Y + t, X + t, s), box(Y + 2 * t, X + 2 * t, s - 2 * t)
            mi = si / (s - 2 * t) ** 2; mr = (ss - si) / (s * s - (s - 2 * t) ** 2); ms = (so - ss) / (o * o - s * s)
            best = max(best, float(np.minimum(mi - mr, ms - mr).max()))
    return best


def hfmf(c):
    c = c.astype(np.float32)
    hi = cv2.GaussianBlur(c, (0, 0), 1.2) - cv2.GaussianBlur(c, (0, 0), 2.5); mid = cv2.GaussianBlur(c, (0, 0), 2.5) - cv2.GaussianBlur(c, (0, 0), 6.0)
    b = float(mid[14:114, 12:68].var())
    return float(hi[14:114, 12:68].var()) / b if b > 1e-3 else None


def usm(g, sb, s, a):
    x = g.astype(np.float32); black = g <= 8
    if sb > 0:
        x = cv2.GaussianBlur(x, (0, 0), sb)
    if a > 0:
        x = x + a * (x - cv2.GaussianBlur(x, (0, 0), s))
    x = np.clip(np.rint(x), 9, 254).astype(np.uint8); x[black] = g[black]
    return x


def stats(crops):
    rs = np.array([ring_score(c) for c in crops]); hm = [v for v in (hfmf(c) for c in crops) if v is not None]
    return {'ring_p50': round(float(np.median(rs)), 2), 'ring_p90': round(float(np.percentile(rs, 90)), 2), 'ring_p99': round(float(np.percentile(rs, 99)), 2), 'hfmf_p50': round(float(np.median(hm)), 4)}, rs


def auc(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float); allv = np.concatenate([a, b]); _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    cs = np.cumsum(cnt); r = ((cs - cnt + cs - 1) / 2.0)[inv]
    return round(float((r[:len(a)].sum() - len(a) * (len(a) - 1) / 2) / (len(a) * len(b))), 3)


rng = random.Random(77)
rows0 = [r for r in csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8')) if pathlib.Path(r['key']).stem in SEG0]
arr0 = np.load(ROOT / 'runs/submit/v5c/crops_ir/crops_IR.npy', mmap_mode='r')
unf = [r for r in rows0 if f"{pathlib.Path(r['key']).stem}|{int(r['obj'])}" not in FLAG]; flg = [r for r in rows0 if f"{pathlib.Path(r['key']).stem}|{int(r['obj'])}" in FLAG]
real_u = [np.asarray(arr0[int(r['idx']), 0]) for r in rng.sample(unf, 400)]
real_f = [np.asarray(arr0[int(r['idx']), 0]) for r in flg]
DT = ROOT / 'data/derived/crops_rect_simhe_s61'
rowsT = [r for r in csv.DictReader(open(DT / 'manifest_IR.csv', encoding='utf-8')) if int(r['obj']) % 2 == 0]
arrT = np.load(DT / 'crops_IR.npy', mmap_mode='r')
hot = [r for r in rowsT if r['label'] == 'hotspot' and r['group'] in ('G01', 'G02')]
normG = [r for r in rowsT if r['label'] == 'solar_panel' and r['group'] in ('G01', 'G02')]
normA = [r for r in rowsT if r['label'] == 'solar_panel']
sim_hot = [np.asarray(arrT[int(r['idx']), 0]) for r in hot]
sim_ng = [np.asarray(arrT[int(r['idx']), 0]) for r in rng.sample(normG, 300)]
sim_na = [np.asarray(arrT[int(r['idx']), 0]) for r in rng.sample(normA, 300)]
out = {'n': {'real_unflagged': len(real_u), 'real_flagged': len(real_f), 'sim_hot_G01G02': len(sim_hot), 'sim_norm_G01G02': len(sim_ng), 'sim_norm_all': len(sim_na)}}
ru, _ = stats(real_u); rf, rfs = stats(real_f)
out['real_unflagged'] = ru; out['real_flagged'] = rf; out['real_flagged_frac_ring_ge10'] = round(float((rfs >= 10).mean()), 3)
grid = []
for sb in (0.0, 0.7):
    for s in (1.5, 2.5):
        for a in (0.0, 0.5, 1.0, 1.5):
            if a == 0.0 and s != 1.5:
                continue
            sa, _ = stats([usm(c, sb, s, a) for c in sim_na]); sg, ng = stats([usm(c, sb, s, a) for c in sim_ng]); sh, hs = stats([usm(c, sb, s, a) for c in sim_hot])
            dist = abs(np.log(sa['ring_p50'] / ru['ring_p50'])) + abs(np.log(sa['ring_p90'] / ru['ring_p90'])) + abs(np.log(sa['hfmf_p50'] / ru['hfmf_p50']))
            grid.append({'sb': sb, 's': s, 'a': a, 'norm_all': sa, 'norm_G01G02': sg, 'hot': sh, 'hot_frac_ring_ge10': round(float((hs >= 10).mean()), 3), 'auc_hot_vs_norm_ring': auc(hs, ng), 'dist': round(float(dist), 3)})
out['grid'] = grid
print(json.dumps(out))
