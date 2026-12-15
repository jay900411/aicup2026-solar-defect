# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（只用 CPU，幾分鐘）。
# 段 0 熱點的「物理量」模型：熱點的定義是比周圍模組明顯更熱，所以直接從切片（偽彩色反查成溫度順序的灰階）算溫度特徵：
#   模組本身的分布（中位數、p90、p99、最高、標準差、飽和比例、熱塊面積）、相對周圍環境與同張影像其他模組的差，
#   加上建切片時已算好的 rel_mean、rel_p95、intra_max。
# 偽標籤與分折同自我訓練第二版（正樣本 CNN≥0.05 或 VLM 同意的低分帶；困難負樣本 VLM 不同意的低分帶與 VLM 第 401–800 名；
# 簡單負樣本 CNN<0.001 且 VLM<0.3 且 relhot<0.5；依構圖分 4 折，用 runs/selftrain_seg0_r2/summary.json 的 fold_of_frame）。
# 模型：HistGradientBoosting（類別平衡），每折只用其他 3 折訓練，再對本折打分。
# 輸出（不覆寫）：<ROOT>/runs/featmodel_seg0_r1/oof_scores.json、summary.json。只用測試影像與我們自己的預測，不讀任何標註。
import collections, csv, json, os, pathlib, sys, time
import numpy as np

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
from spkit.ir_band_selection import anchor_threshold, select_band, select_vlm_band
from sklearn.ensemble import HistGradientBoostingClassifier

OUT = ROOT/'runs/featmodel_seg0_r1'
if OUT.exists():
    raise SystemExit(f'refusing to overwrite {OUT}')
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
t0 = time.time()
det_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det = det_doc['pred']
colored = {k: v['colored'] for k, v in det_doc['raw'].items()}
cls = load(ROOT/'runs/submit/v5c/cls_ir.json'); rel_doc = load(ROOT/'runs/submit/v3/relhot_ir.json')
vlm = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']
cnn = {k: {int(o['obj']): o['p_cls'][1] for o in v} for k, v in cls.items()}
rel = {k: {int(o['obj']): o['p_rel'] for o in v} for k, v in rel_doc.items()}
fold_of = load(ROOT/'runs/selftrain_seg0_r2/summary.json')['fold_of_frame']
chosen = lambda p: {(k, int(x['obj'])) for k, rows in p.items() for x in rows if x['p_det'] == 1.0}
t = anchor_threshold(det, cls, colored, vlm, quantile=0.2)
low = chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.01, cnn_high=0.05)) | \
    chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.001, cnn_high=0.01))
dis = {(k, i) for k, i in low if vlm[k][i] < t}
top = {cap: chosen(select_vlm_band(det, cls, rel_doc, colored, vlm, threshold=t, cnn_high=0.001, rel_max=0.5, cap=cap, min_size=100)[0])
       for cap in (400, 800)}
hard = dis | (top[800] - top[400])

crops_dir = ROOT/'runs/submit/v5c/crops_ir'
arr = np.load(crops_dir/'crops_IR.npy', mmap_mode='r')
rows = [r for r in csv.DictReader(open(crops_dir/'manifest_IR.csv', encoding='utf-8')) if r['key'] in fold_of]
idx = np.array([int(r['idx']) for r in rows])
X_img = np.asarray(arr[np.sort(idx)])  # 依 idx 排序讀入，減少隨機讀
order = {v: j for j, v in enumerate(np.sort(idx))}
BLACK = 8


def feats(m, c):
    mv = m[m > BLACK].astype(np.float32); cv = c[c > BLACK].astype(np.float32)
    if mv.size < 20:
        mv = m.reshape(-1).astype(np.float32)
    if cv.size < 20:
        cv = c.reshape(-1).astype(np.float32)
    med = np.median(mv); mad = np.median(np.abs(mv - med)) * 1.4826 + 1.0
    q = np.percentile(mv, [50, 90, 99]); cq = np.percentile(cv, [50, 90])
    return [mv.mean(), mv.std(), q[0], q[1], q[2], mv.max(), float((mv >= 250).mean()), float((mv >= med + 3 * mad).mean()),
            cv.mean(), cq[0], cq[1], q[2] - cq[1], mv.mean() - cv.mean(), mv.max() - cq[1]]


F = np.array([feats(X_img[order[int(r['idx'])], 0], X_img[order[int(r['idx'])], 1]) for r in rows], np.float32)
keys = [(r['key'], int(r['obj'])) for r in rows]
# 同張影像其他模組的相對量：模組平均、p99 減去該影像所有模組的中位數
by_img = collections.defaultdict(list)
for j, (k, _) in enumerate(keys):
    by_img[k].append(j)
rel_img = np.zeros((len(rows), 2), np.float32)
for k, js in by_img.items():
    js = np.array(js)
    rel_img[js, 0] = F[js, 0] - np.median(F[js, 0]); rel_img[js, 1] = F[js, 4] - np.median(F[js, 4])
man = np.array([[float(r['rel_mean']), float(r['rel_p95']), float(r['intra_max'])] for r in rows], np.float32)
X = np.concatenate([F, rel_img, man], 1)
names = ['m_mean', 'm_std', 'm_p50', 'm_p90', 'm_p99', 'm_max', 'm_sat250', 'm_hotblob', 'c_mean', 'c_p50', 'c_p90',
         'p99_minus_cp90', 'mean_minus_cmean', 'max_minus_cp90', 'mean_minus_imgmed', 'p99_minus_imgmed', 'rel_mean', 'rel_p95', 'intra_max']


def label(ki):
    k, i = ki; c, v, r = cnn[k][i], vlm[k][i], rel[k][i]
    if c >= 0.05 or (0.001 <= c < 0.05 and v >= t):
        return 1
    if ki in hard or (c < 0.001 and v < 0.3 and r < 0.5):
        return 0
    return -1


y = np.array([label(ki) for ki in keys]); fold = np.array([fold_of[k] for k, _ in keys])
oof = np.zeros(len(rows)); info = {}
for f in range(4):
    tr = (fold != f) & (y >= 0); te = fold == f
    w = np.where(y[tr] == 1, (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), 1.0)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=f)
    clf.fit(X[tr], y[tr], sample_weight=w)
    oof[te] = clf.predict_proba(X[te])[:, 1]
    info[f] = {'train': int(tr.sum()), 'pos': int((y[tr] == 1).sum()), 'held': int(te.sum())}
scores = collections.defaultdict(dict)
for (k, i), v in zip(keys, oof):
    scores[k][i] = round(float(v), 5)
OUT.mkdir(parents=True)
(OUT/'oof_scores.json').write_text(json.dumps(scores), encoding='utf-8')
(OUT/'summary.json').write_text(json.dumps({'features': names, 'folds': info, 'seconds': round(time.time() - t0, 1)}, indent=1), encoding='utf-8')
print(json.dumps({'modules': len(rows), 'folds': info, 'seconds': round(time.time() - t0, 1)}))
