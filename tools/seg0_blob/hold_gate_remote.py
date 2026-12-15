# 經 stdin 送到 5090（只讀）：臂 v3 上傳前關卡①——留出模擬（不同種子、訓練沒看過）上，v3 分不分得開正例和負例。
#   整體、各產生程式內（同一支的正對負）、以及「亮度對齊後」（依峰值五分位分層，各層內算 AUC 再依個數加權）。
#   接近 0.5＝模型只學到亮度這類表面差異、沒有可轉移的東西 → 不上傳。
import csv, json, pathlib, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
H = A / 'v3hold_crops'
rows = list(csv.DictReader(open(H / 'manifest_IR.csv', encoding='utf-8'))); arr = np.load(H / 'crops_IR.npy', mmap_mode='r')


def peak_area(c):
    g0 = np.asarray(c).astype(np.float32); m = g0 > 8
    g = cv2.GaussianBlur(g0, (0, 0), 1.0); inner = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if inner.sum() < 100:
        return np.nan, np.nan
    p50 = float(np.median(g0[m])); gi = np.where(inner, g, -1e9); k = int(np.argmax(gi)); py, px = divmod(k, g.shape[1]); pk = float(g[py, px]) - p50
    if pk < 3:
        return pk, 0.0
    mk = ((g >= p50 + 0.5 * pk) & inner).astype(np.uint8); n, lab = cv2.connectedComponents(mk, connectivity=8)
    return pk, float((lab == lab[py, px]).sum())


PA = np.array([peak_area(arr[int(r['idx']), 0]) for r in rows])
y = np.array([1 if r['label'] == 'hotspot' else 0 for r in rows]); kind = [r['key'].split('/')[-1] for r in rows]


def auc(s, yy):
    s = np.asarray(s, float); yy = np.asarray(yy)
    o = np.argsort(s, kind='mergesort'); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)  # 同分取平均名次
    sums = np.bincount(inv, weights=r); r = (sums / cnt)[inv]
    n1 = yy.sum(); n0 = len(yy) - n1
    return float((r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float('nan')


def strat(s, yy, z, nb=5):
    ok = ~np.isnan(z); s, yy, z = s[ok], yy[ok], z[ok]
    e = np.quantile(z, np.linspace(0, 1, nb + 1)); b = np.clip(np.searchsorted(e, z, side='right') - 1, 0, nb - 1)
    tot, w = 0.0, 0
    for i in range(nb):
        m = b == i
        if yy[m].sum() >= 5 and (1 - yy[m]).sum() >= 5:
            n = int(m.sum()); tot += auc(s[m], yy[m]) * n; w += n
    return round(tot / w, 3) if w else None


res = {'n': len(rows), 'pos': int(y.sum()), 'peak_q_pos': [round(float(np.nanpercentile(PA[y == 1, 0], q)), 1) for q in (25, 50, 75)],
       'peak_q_neg': [round(float(np.nanpercentile(PA[y == 0, 0], q)), 1) for q in (25, 50, 75)], 'peak_only_auc': round(auc(np.nan_to_num(PA[:, 0]), y), 3), 'seeds': {}}
G = {'shape2b': ('pos_cells', 'pos_substring', 'neg_blob', 'neg_streak'), 'st': ('pos_st', 'neg_st'), 'sq2': ('pos_sq2', 'neg_sq2')}
for s in '012':
    f = A / 'arm2b_v3' / f'arm2b_all_s{s}_hold.json'
    if not f.exists():
        continue
    d = json.loads(f.read_text(encoding='utf-8')); pos = {}
    sc = []
    for r in rows:
        i = pos.get(r['key'], 0); pos[r['key']] = i + 1; sc.append(float(d[r['key']][i]['lp_cls'][1]))
    sc = np.array(sc)
    out = {'all': round(auc(sc, y), 3), 'peak_matched': strat(sc, y, PA[:, 0]), 'area_matched': strat(sc, y, PA[:, 1])}
    for g, ks in G.items():
        m = np.array([k in ks for k in kind]); out[g] = round(auc(sc[m], y[m]), 3)
    res['seeds'][s] = out
print(json.dumps(res, ensure_ascii=False))
