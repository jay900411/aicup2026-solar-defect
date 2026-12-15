# 經 stdin 送到 5090（只讀）：孤立亮斑量尺 B 的官方標籤檢查——訓練集在段 0 尺度的模擬切片（crops_rect_simhe_s61，每模組取 obj 偶數那列）。
# 各航次：官方熱點／正常的列數與影格數；熱點對正常的 AUC；熱點裡 B 低於該航次正常第 90／95 百分位的比例；熱點亮斑的位置分布。
# 另報段 0 沒旗標模組的 p90（23.63）當絕對門檻時，各航次官方熱點低於它的比例。
import collections, csv, json, pathlib, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
D = ROOT / 'data/derived/crops_rect_simhe_s61'
rows = [r for r in csv.DictReader(open(D / 'manifest_IR.csv', encoding='utf-8')) if int(r['obj']) % 2 == 0 and r['label'] in ('hotspot', 'solar_panel')]
arr = np.load(D / 'crops_IR.npy', mmap_mode='r')
H, W = 128, 80
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)


def isoblob(g):
    g = np.asarray(g).astype(np.float32); valid = g > 8
    s = cv2.GaussianBlur(g, (0, 0), 1.5)
    d = cv2.GaussianBlur(g, (0, 0), 2.0) - cv2.GaussianBlur(g, (0, 0), 6.0)
    d = np.where(valid, d, -1e9)
    best = (-1e9, 0, 0)
    for _ in range(6):
        kk = int(np.argmax(d)); py, px = divmod(kk, W)
        if d[py, px] <= -1e8:
            break
        r2 = (xx - px) ** 2 + (yy - py) ** 2
        core = float(s[r2 <= 3.5 ** 2].mean())
        ring = (r2 >= 49) & (r2 <= 121) & valid
        ang = np.arctan2(yy - py, xx - px)
        qs = []
        for lo, hi in ((-np.pi / 4, np.pi / 4), (np.pi / 4, 3 * np.pi / 4), (-3 * np.pi / 4, -np.pi / 4)):
            m = ring & (ang >= lo) & (ang < hi)
            if int(m.sum()) >= 12:
                qs.append(float(s[m].mean()))
        m = ring & ((ang >= 3 * np.pi / 4) | (ang < -3 * np.pi / 4))
        if int(m.sum()) >= 12:
            qs.append(float(s[m].mean()))
        if len(qs) >= 2:
            c = core - max(qs)
            if c > best[0]:
                best = (c, px, py)
        d[r2 <= 64] = -1e9
    return best


def zone(x, y):
    if x >= 66.7:
        return 'right'
    if x < 13.3:
        return 'left'
    if y < 12.8 or y >= 115.2:
        return 'short_mid' if abs(x - 40) < 10 else 'short_other'
    return 'inner'


def auc(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float); allv = np.concatenate([a, b]); _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    cs = np.cumsum(cnt); r = ((cs - cnt + cs - 1) / 2.0)[inv]
    return round(float((r[:len(a)].sum() - len(a) * (len(a) - 1) / 2) / (len(a) * len(b))), 3)


rng = np.random.default_rng(28)
byg = collections.defaultdict(lambda: {'hot': [], 'norm': []})
for r in rows:
    byg[r['group']]['hot' if r['label'] == 'hotspot' else 'norm'].append(r)
out = {}
for g in sorted(byg):
    hot = byg[g]['hot']; norm = byg[g]['norm']
    if len(norm) > 1500:
        norm = [norm[i] for i in sorted(rng.choice(len(norm), 1500, replace=False))]
    bh = [isoblob(arr[int(r['idx']), 0]) for r in hot]; bn = [isoblob(arr[int(r['idx']), 0]) for r in norm]
    nb = np.array([b[0] for b in bn]) if bn else np.array([0.0])
    p90, p95 = float(np.percentile(nb, 90)), float(np.percentile(nb, 95))
    rec = {'n_hot': len(hot), 'hot_frames': len({r['frame'] for r in hot}), 'n_norm_used': len(norm), 'norm_p50': round(float(np.median(nb)), 1), 'norm_p90': round(p90, 1), 'norm_p95': round(p95, 1)}
    if hot:
        hb = np.array([b[0] for b in bh])
        rec.update({'auc_hot_vs_norm': auc(hb, nb), 'hot_B_median': round(float(np.median(hb)), 1), 'hot_below_norm_p90': round(float((hb < p90).mean()), 3), 'hot_below_norm_p95': round(float((hb < p95).mean()), 3),
                    'hot_below_23.63': round(float((hb < 23.63).mean()), 3), 'hot_zone': dict(collections.Counter(zone(b[1], b[2]) for b in bh))})
    rec['norm_zone_above_p95'] = dict(collections.Counter(zone(b[1], b[2]) for b in bn if b[0] >= p95))
    out[g] = rec
print(json.dumps(out, ensure_ascii=False))
