# 經 stdin 送到 5090（只讀，除錯用）：模擬正常板子和真實段 0 的差，是模擬流程哪一步造成的。
# 三組各 3000 片（模擬兩組是同一批列）：真實段 0 沒旗標（部署切片）、模擬沒加模糊（crops_rect_simhe_s61）、模擬加模糊（simhe_s61b）。
# 同 normal_realism_remote.py 的 8 個量與「分真假」AUC；另查影格框外塗黑：訓練影格與段 0 測試影格裡近黑（≤8）像素的比例，
# 以及訓練影格非黑像素有多少落在真值框外。
import csv, json, pathlib, random, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
SK = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
sys.path.insert(0, str(ROOT / 'code_releases' / 'hardneg-fb291de' / 'src'))
from spkit.data.labelme import load_train_gt  # noqa: E402
FLAGS = set(json.loads(r"""__FLAGS__"""))
SEG0 = set(json.loads(r"""__SEG0__"""))
rng = random.Random(1129)
man0 = [(pathlib.Path(r['key']).stem, int(r['obj']), int(r['idx']), r['key']) for r in csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8'))]
real_ids = [i for s, o, i, k in man0 if s in SEG0 and f'{s}|{o}' not in FLAGS]
arr0 = np.load(ROOT / 'runs/submit/v5c/crops_ir/crops_IR.npy', mmap_mode='r')
rows_b = list(csv.DictReader(open(SK / 'simhe_s61b' / 'manifest_IR.csv', encoding='utf-8')))
rows_n = list(csv.DictReader(open(ROOT / 'data/derived/crops_rect_simhe_s61' / 'manifest_IR.csv', encoding='utf-8')))
assert len(rows_b) == len(rows_n) and all(a['key'] == b['key'] and a['obj'] == b['obj'] and a['idx'] == b['idx'] for a, b in zip(rows_b, rows_n))
sim_ids = [int(r['idx']) for r in rows_b if r['label'] == 'solar_panel' and int(r['obj']) % 2 == 0]
arrb = np.load(SK / 'simhe_s61b' / 'crops_IR.npy', mmap_mode='r'); arrn = np.load(ROOT / 'data/derived/crops_rect_simhe_s61' / 'crops_IR.npy', mmap_mode='r')
N = 3000
ri = sorted(rng.sample(real_ids, N)); si = sorted(rng.sample(sim_ids, N))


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
G = {'真實段0沒旗標': np.array([f for f in (feats(np.asarray(arr0[i, 0])) for i in ri) if f is not None]),
     '模擬沒加模糊': np.array([f for f in (feats(np.asarray(arrn[i, 0])) for i in si) if f is not None]),
     '模擬加模糊': np.array([f for f in (feats(np.asarray(arrb[i, 0])) for i in si) if f is not None])}
out = {'median': {n: {g: round(float(np.median(G[g][:, j])), 3) for g in G} for j, n in enumerate(NAMES)},
       'p90': {n: {g: round(float(np.percentile(G[g][:, j], 90)), 4) for g in G} for j, n in enumerate(NAMES)}}
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import cross_val_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
for sg in ('模擬沒加模糊', '模擬加模糊'):
    X = np.vstack([G['真實段0沒旗標'], G[sg]]); y = np.r_[np.ones(len(G['真實段0沒旗標'])), np.zeros(len(G[sg]))]
    Xs = StandardScaler().fit_transform(X)
    out[f'auc_real_vs_{sg}'] = round(float(cross_val_score(LogisticRegression(max_iter=2000), Xs, y, cv=5, scoring='roc_auc').mean()), 3)
    out[f'single_auc_{sg}'] = {n: round(float(cross_val_score(LogisticRegression(max_iter=1000), Xs[:, [j]], y, cv=5, scoring='roc_auc').mean()), 3) for j, n in enumerate(NAMES)}
# 框外塗黑
tr = ROOT / 'data/train/9_16_train_set/train'
gt = load_train_gt(str(tr), modalities=('IR',))
ks = rng.sample(sorted(gt), 30)
bl = []
for k in ks:
    g = cv2.imread(str(tr / 'IR' / 'image' / pathlib.Path(k).name), cv2.IMREAD_GRAYSCALE)
    msk = np.zeros(g.shape, np.uint8)
    for o in gt[k]:
        cv2.fillPoly(msk, [np.round(np.array(o['points'], np.float32)).astype(np.int32)], 1)
    nb = g > 8
    bl.append([float((g <= 8).mean()), float((nb & (msk == 0)).sum() / max(nb.sum(), 1))])
test_dir = None
for cand in ('data/test', 'data/test_set', 'data/public_test'):
    if (ROOT / cand).exists():
        test_dir = ROOT / cand; break
tb = []
seg0_keys = sorted({k for s, o, i, k in man0 if s in SEG0})
for k in rng.sample(seg0_keys, min(30, len(seg0_keys))):
    p = pathlib.Path(k)
    if not p.is_absolute():
        hits = list((ROOT / 'data').rglob(p.name))[:1] if test_dir is None else list(test_dir.rglob(p.name))[:1]
        p = hits[0] if hits else p
    g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if g is not None:
        tb.append(float((g <= 8).mean()))
out['train_frame_black_frac_median'] = round(float(np.median([b[0] for b in bl])), 4)
out['train_frame_nonblack_outside_gt_median'] = round(float(np.median([b[1] for b in bl])), 4)
out['seg0_test_frame_black_frac_median'] = round(float(np.median(tb)), 4) if tb else None
out['n_seg0_frames_read'] = len(tb)
print(json.dumps(out, ensure_ascii=False))
