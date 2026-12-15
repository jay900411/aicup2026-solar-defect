# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行（只用 CPU）。
# 物理量模型建議加入的熱點（runs/featmodel_seg0_r1/c_batch_feat.json 的 add），依來源分組，和段 0 一般模組比較：
#   模組 p99、飽和比例（≥250）、模組 p99 減周圍 p90、CNN 熱點機率、零樣本 VLM 分數、物理量模型分數。
# 只用測試影像推論與我們自己的預測，不讀任何標註。
import collections, csv, json, os, pathlib, statistics, sys
import numpy as np

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
from spkit.ir_band_selection import anchor_threshold, select_band, select_vlm_band

load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
det_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det = det_doc['pred']
colored = {k: v['colored'] for k, v in det_doc['raw'].items()}
cls = load(ROOT/'runs/submit/v5c/cls_ir.json'); rel_doc = load(ROOT/'runs/submit/v3/relhot_ir.json')
vlm = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']
cnn = {k: {int(o['obj']): o['p_cls'][1] for o in v} for k, v in cls.items()}
feat = {k: {int(i): v for i, v in d.items()} for k, d in load(ROOT/'runs/featmodel_seg0_r1/oof_scores.json').items()}
batch = load(ROOT/'runs/featmodel_seg0_r1/c_batch_feat.json')
add = {(k, int(i)) for k, i in batch['add']}
chosen = lambda p: {(k, int(x['obj'])) for k, rows in p.items() for x in rows if x['p_det'] == 1.0}
t = anchor_threshold(det, cls, colored, vlm, quantile=0.2)
top = {cap: chosen(select_vlm_band(det, cls, rel_doc, colored, vlm, threshold=t, cnn_high=0.001, rel_max=0.5, cap=cap, min_size=100)[0])
       for cap in (400, 800, 1200)}
low = chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.01, cnn_high=0.05)) | \
    chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.001, cnn_high=0.01))
dis = {(k, i) for k, i in low if vlm[k][i] < t}
v9c = chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.0, cnn_high=0.001, rel_min=0.5))
src = lambda ki: 'v9d' if ki in top[400] else 'vlm2' if ki in top[800] else 'band3' if ki in top[1200] else 'dis' if ki in dis else 'v9c' if ki in v9c else 'other'
crops_dir = ROOT/'runs/submit/v5c/crops_ir'
arr = np.load(crops_dir/'crops_IR.npy', mmap_mode='r')
idx_of = {(r['key'], int(r['obj'])): int(r['idx']) for r in csv.DictReader(open(crops_dir/'manifest_IR.csv', encoding='utf-8')) if r['key'] in feat}


def phys(ki):
    m = np.asarray(arr[idx_of[ki], 0]); c = np.asarray(arr[idx_of[ki], 1])
    mv = m[m > 8].astype(np.float32); cv = c[c > 8].astype(np.float32)
    mv = mv if mv.size >= 20 else m.reshape(-1).astype(np.float32); cv = cv if cv.size >= 20 else c.reshape(-1).astype(np.float32)
    return np.percentile(mv, 99), float((mv >= 250).mean()), np.percentile(mv, 99) - np.percentile(cv, 90)


def summary(S):
    P = [phys(ki) for ki in S]
    med = lambda xs: round(float(statistics.median(xs)), 3)
    return {'n': len(S), 'p99': med([p[0] for p in P]), 'sat250': med([p[1] for p in P]), 'p99_minus_ctx90': med([p[2] for p in P]),
            'cnn': med([cnn[k][i] for k, i in S]), 'vlm': med([vlm[k][i] for k, i in S]), 'feat': med([feat[k][i] for k, i in S])}


groups = collections.defaultdict(list)
for ki in add:
    groups[src(ki)].append(ki)
rng = np.random.default_rng(0)
all_seg0 = [(k, i) for k in feat for i in feat[k]]
sample = [all_seg0[j] for j in rng.choice(len(all_seg0), 1000, replace=False)]
out = {g: summary(S) for g, S in sorted(groups.items())}
out['random_seg0_1000'] = summary(sample)
c05 = [(k, i) for k in feat for i in feat[k] if cnn[k][i] >= 0.05]
out['cnn>=0.05_seg0(0.82)'] = summary(c05)
print(json.dumps(out, ensure_ascii=False, indent=1))
