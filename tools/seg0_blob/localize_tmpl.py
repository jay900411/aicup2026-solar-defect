# 經 stdin 送到 5090（只讀，除錯用的診斷，11/29 檢查第 1 點）：4x 比 2gsxb 變差的是哪些板子。
# A. G04 留出：舊模型（臂 0）前 2×熱點數的候選裡，每列在兩臂各 6 個種子的平均名次（列內百分位）；
#    列出 4x 比 2gsxb 排得更像熱點的正常列（上升最多 12）與排得更不像的熱點列（下降最多 12），附 s61b 切片的灰階統計。
# B. 段 0：各臂三種子在全部段 0 模組上的平均名次（百分位）；回傳每臂每個模組的名次（給本機算排名空間的量尺，含現行 B）；
#    4x 前 1052 名裡、2gsxb 前 1052 名以外的沒旗標模組，隨機 30 個畫切片。
# 兩張圖都標「診斷」，不用於目視審查。
import base64, csv, json, pathlib, random, sys, collections
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
SK = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
D = json.loads(r"""__D__""")
FLAGS = set(D['flags']); SEG0 = set(D['seg0'])
H, W = 128, 80; z = 2


def pct(vals):
    v = np.asarray(vals, float); _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True); cs = np.cumsum(cnt)
    return ((cs - cnt + cs - 1) / 2.0)[inv] / max(len(v) - 1, 1)


def stats(g):
    g = np.asarray(g).astype(np.float32); m = g > 8; v = g[m] if m.sum() > 20 else g.ravel()
    p50 = float(np.percentile(v, 50)); return round(p50, 1), round(float(np.percentile(v, 95)) - p50, 1), round(float(v.max()) - p50, 1)


def tile(g, txt):
    t = cv2.cvtColor(cv2.resize(np.asarray(g), (W * z, H * z), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
    cv2.rectangle(t, (0, 0), (t.shape[1], 12), (0, 0, 0), -1)
    cv2.putText(t, txt, (2, 9), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def sheet(rows_of_tiles):
    lines = []
    for ts in rows_of_tiles:
        line = []
        for t in ts:
            line += [t, np.full((t.shape[0], 4, 3), 255, np.uint8)]
        lines.append(np.pad(np.concatenate(line, 1), ((0, 8), (0, 0), (0, 0))))
    w = max(l.shape[1] for l in lines)
    img = np.concatenate([np.pad(l, ((0, 0), (0, w - l.shape[1]), (0, 0))) for l in lines], 0)
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90]); return base64.b64encode(buf.tobytes()).decode()


out = {}
# ── A. G04 ──
man = {(r['key'], int(r['obj'])): (r['group'], r['label'], r['frame']) for r in csv.DictReader(open(ROOT / 'data/derived/crops_rect/manifest_IR.csv', encoding='utf-8'))}
s61b = SK / 'simhe_s61b'
sidx = {(r['key'], int(r['obj'])): int(r['idx']) for r in csv.DictReader(open(s61b / 'manifest_IR.csv', encoding='utf-8'))}
sarr = np.load(s61b / 'crops_IR.npy', mmap_mode='r')


def load(path):
    d = json.loads(pathlib.Path(path).read_text(encoding='utf-8'))
    return {(k, int(e['obj'])): (float(e['lp_cls'][1]) if 'lp_cls' in e else float(np.log(max(e['p_cls'][1], 1e-12))))
            for k, lst in d.items() for e in lst if int(e['obj']) % 2 == 0}


_cache = {}


def load_c(p):  # 每個分數檔只讀一次（11/29 第一版在逐列迴圈裡重讀，跑超過 10 分鐘被停掉）
    p = str(p)
    if p not in _cache:
        _cache[p] = load(p)
    return _cache[p]


base_paths = sorted((ROOT / 'runs/research_20261119/lp').glob('ir_rect_noctx_lofo1_G4_s*_s61.json'))
base = load(base_paths[0])
rows = [ko for ko in base if man.get(ko, (None,))[0] == 'G04' and man[ko][1] in ('hotspot', 'solar_panel')]
y = np.array([man[ko][1] == 'hotspot' for ko in rows])
a0 = np.mean([pct([load_c(p)[ko] for ko in rows]) for p in base_paths], axis=0)
top = np.argsort(-a0, kind='mergesort')[:int(2 * y.sum())]
P4 = [SK / 'arm2b_4x' / f'arm2b_G4_s{s}_s61b.json' for s in range(6)]
PG = [SK / 'arm2b_2gsxb' / f'arm2b_G4_s{s}_s61b.json' for s in range(3)] + [SK / 'arm2b_2gsxbc' / f'arm2b_G4_s{s}_s61b.json' for s in range(3, 6)]
m4 = np.mean([pct([load_c(p)[ko] for ko in rows]) for p in P4], axis=0)
mg = np.mean([pct([load_c(p)[ko] for ko in rows]) for p in PG], axis=0)
dd = m4 - mg
tn = [i for i in top if not y[i]]; th = [i for i in top if y[i]]
rose = sorted(tn, key=lambda i: -dd[i])[:12]; fell = sorted(th, key=lambda i: dd[i])[:12]
st = lambda i: stats(sarr[sidx[rows[i]], 0])  # noqa: E731
out['g04'] = {'n_rows': len(rows), 'n_hot': int(y.sum()), 'n_top': len(top), 'top_normals': len(tn), 'top_hot': len(th),
              'top_normals_d_median': round(float(np.median(dd[tn])), 3), 'top_hot_d_median': round(float(np.median(dd[th])), 3),
              'all_normals_d_median': round(float(np.median(dd[~y])), 3), 'all_hot_d_median': round(float(np.median(dd[y])), 3),
              'rose': [[rows[i][0], rows[i][1], round(float(dd[i]), 3), round(float(mg[i]), 3), round(float(m4[i]), 3), st(i)] for i in rose],
              'fell': [[rows[i][0], rows[i][1], round(float(dd[i]), 3), round(float(mg[i]), 3), round(float(m4[i]), 3), st(i)] for i in fell],
              'stats_top_normals_median': [round(float(np.median([st(i)[j] for i in tn])), 1) for j in range(3)],
              'stats_rose_median': [round(float(np.median([st(i)[j] for i in rose])), 1) for j in range(3)],
              'stats_top_hot_median': [round(float(np.median([st(i)[j] for i in th])), 1) for j in range(3)],
              'stats_fell_median': [round(float(np.median([st(i)[j] for i in fell])), 1) for j in range(3)]}
out['g04_sheet'] = sheet([[tile(sarr[sidx[rows[i]], 0], 'N +%.2f' % dd[i]) for i in rose[:6]], [tile(sarr[sidx[rows[i]], 0], 'N +%.2f' % dd[i]) for i in rose[6:12]],
                          [tile(sarr[sidx[rows[i]], 0], 'H %.2f' % dd[i]) for i in fell[:6]], [tile(sarr[sidx[rows[i]], 0], 'H %.2f' % dd[i]) for i in fell[6:12]]])
# ── B. 段 0 ──
man0 = {}
for r in csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8')):
    man0[(pathlib.Path(r['key']).stem, int(r['obj']))] = int(r['idx'])
arr0 = np.load(ROOT / 'runs/submit/v5c/crops_ir/crops_IR.npy', mmap_mode='r')
ARMS = {'1b': 'arm2b_1b', '2r4': 'arm2b_2r4', '2f': 'arm2b_2f', '2gsx': 'arm2b_2gsx', '2gsxb': 'arm2b_2gsxb', '4x': 'arm2b_4x', 'arm1all': 'arm1all'}
ranks = {}
keys = None
for name, d in ARMS.items():
    R = []
    for s in range(3):
        f = SK / d / (f'arm2b_all_s{s}_seg0.json' if d.startswith('arm2b') else f'arm1all_s{s}_seg0.json')
        dj = json.loads(f.read_text(encoding='utf-8'))
        m = {f"{pathlib.Path(k).stem}|{int(e['obj'])}": float(e['lp_cls'][1]) for k, lst in dj.items() if pathlib.Path(k).stem in SEG0 for e in lst}
        if keys is None:
            keys = sorted(m)
        assert set(m) == set(keys), (name, s)
        R.append(pct([m[k] for k in keys]))
    ranks[name] = np.mean(R, axis=0)
out['seg0_keys'] = keys
out['seg0_ranks'] = {n: [round(float(x), 5) for x in v] for n, v in ranks.items()}
isflag = np.array([k in FLAGS for k in keys])
nf = int(isflag.sum())
t4 = set(np.argsort(-ranks['4x'], kind='mergesort')[:nf]); tg = set(np.argsort(-ranks['2gsxb'], kind='mergesort')[:nf])
risers = sorted(i for i in t4 - tg if not isflag[i])
rng = random.Random(1129)
pick = rng.sample(risers, min(30, len(risers)))
out['seg0_risers'] = {'n_unflagged_in_4x_top_not_2gsxb_top': len(risers), 'picked': [keys[i] for i in pick],
                      'stats_picked_median': [round(float(np.median([stats(arr0[man0[(keys[i].split('|')[0], int(keys[i].split('|')[1]))], 0])[j] for i in pick])), 1) for j in range(3)],
                      'stats_unflagged_sample_median': [round(float(np.median([stats(arr0[man0[(keys[i].split('|')[0], int(keys[i].split('|')[1]))], 0])[j] for i in rng.sample([i for i in range(len(keys)) if not isflag[i]], 300)])), 1) for j in range(3)]}
tl = [tile(arr0[man0[(keys[i].split('|')[0], int(keys[i].split('|')[1]))], 0], keys[i]) for i in pick]
out['seg0_sheet'] = sheet([tl[j:j + 6] for j in range(0, len(tl), 6)])
print(json.dumps(out, ensure_ascii=False))
