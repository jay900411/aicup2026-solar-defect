# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（只用 CPU）。
# 參考點：以前從「舊 CNN 幾乎為 0」的區域挑出、命中率已實測或可由實測推得的集合，在 norm=image 6 模型集成上的分數分布，
# 和這次要加的候選（從沒量過區域的第 1–100、101–200、201–300 名）並排，給加入那一步的命中率一個有依據的估計：
#   st129 的非 v9c 部分（73 個；st129 整體 0.445、其中 v9c 部分依 v9c 整體約 0.26–0.35 推得約 0.5–0.6）、
#   A 加入的 100 個（淨增 +16.1 推得命中率明顯高於 v9d 被拿掉的 216 個）、v9d 保留與被拿掉的部分、
#   物理量 210 個（0.20）裡原本在從沒量過區域的那些、VLM 第 401–800 名（0.092）。
# 只用我們自己的預測與帶層級的公開量測，不讀任何標註。
import json, os, pathlib, sys
import numpy as np

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
from spkit.ir_band_selection import anchor_threshold, select_band, select_vlm_band  # noqa: E402

load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
SRC_PATH = globals().get('SRC_PATH', 'runs/research_20261112/scores_ens_seeds_e8e12.json'); SRC_KIND = globals().get('SRC_KIND', 'logit')
_lg = lambda p: float(np.log(min(max(p, 1e-7), 1 - 1e-7) / (1 - min(max(p, 1e-7), 1 - 1e-7))))
ens = {(k, int(i)): (float(v) if SRC_KIND == 'logit' else _lg(float(v))) for k, d in load(ROOT/SRC_PATH).items() for i, v in d.items()}
det_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det = det_doc['pred']
colored = {k: v['colored'] for k, v in det_doc['raw'].items()}
cls = load(ROOT/'runs/submit/v5c/cls_ir.json'); rel_doc = load(ROOT/'runs/submit/v3/relhot_ir.json')
vlm = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']
v5c = load(ROOT/'runs/submit/v5c/submission.json'); v10 = load(ROOT/'runs/submit/v10/submission.json')
chosen = lambda p: {(k, int(x['obj'])) for k, rows in p.items() for x in rows if x['p_det'] == 1.0}
t = anchor_threshold(det, cls, colored, vlm, quantile=0.2)
top = {cap: chosen(select_vlm_band(det, cls, rel_doc, colored, vlm, threshold=t, cnn_high=0.001, rel_max=0.5, cap=cap, min_size=100)[0])
       for cap in (400, 800, 1200)}
low = chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.01, cnn_high=0.05)) | \
    chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.001, cnn_high=0.01))
dis = {(k, i) for k, i in low if vlm[k][i] < t}
vlm2, band3, v9d = top[800] - top[400], top[1200] - top[800], top[400]
v9c = chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.0, cnn_high=0.001, rel_min=0.5))
st = {(k, int(i)) for k, i in load(ROOT/'runs/selftrain_seg0_r2/file3_candidates.json')['positions']}
st129 = st - dis - vlm2 - band3
nb = load(ROOT/'runs/selftrain_seg0_r2/next_batch.json')
rem321 = {(k, int(i)) for k, i in nb['remove']}; add100 = {(k, int(i)) for k, i in nb['add']}
rm216, rm105 = rem321 & v9d, rem321 - v9d
c210 = {(k, int(i)) for k, i in load(ROOT/'runs/featmodel_seg0_r1/c_batch_final.json')['add']}
c05 = {(k, i) for k in det for i, o in enumerate(v5c[k]) if o['label'] == 'hotspot' and colored[k]}
measured_pre = c05 | low | vlm2 | v9d | v9c | st | add100 | rem321  # 物理量那批之外的量過集合
v10_hot = {(k, i) for k in det for i, o in enumerate(v10[k]) if o['label'] == 'hotspot'}
H = ((v10_hot - dis) | st129 | add100) - rem321
measured = measured_pre | c210
pool = sorted((ki for ki in ens if ki not in measured and ki not in H), key=lambda ki: -ens[ki])
sig = lambda z: 1 / (1 + np.exp(-z))
S = {'st129_non_v9c (≈0.5–0.6)': st129 - v9c, 'add100 (A 加入，高)': add100, 'v9d_kept (v9d 0.33 的保留部分)': v9d - rm216,
     'rm216 (v9d 被拿掉)': rm216, 'c210_from_unmeasured (0.20 的一部分)': c210 - measured_pre, 'c210_all (0.20)': c210,
     'vlm2 (0.092)': vlm2, 'v9c_rest (v9c 0.26 扣掉 st129)': v9c - st129,
     'cand_rank_1_100': set(pool[:100]), 'cand_rank_101_200': set(pool[100:200]), 'cand_rank_201_300': set(pool[200:300]),
     'cand_rank_301_500': set(pool[300:500])}
out = {}
for n, s in S.items():
    v = np.array([ens[ki] for ki in s if ki in ens])
    out[n] = {'n': int(len(v)), 'p_median': round(float(sig(np.median(v))), 5) if len(v) else None,
              'p_q25_q75': [round(float(sig(np.percentile(v, 25))), 5), round(float(sig(np.percentile(v, 75))), 5)] if len(v) else None,
              'frac_above_rank100_min': round(float(np.mean(v >= ens[pool[99]])), 3) if len(v) else None}
out['rank100_min_p'] = round(float(sig(ens[pool[99]])), 5); out['rank300_min_p'] = round(float(sig(ens[pool[299]])), 5)
print(json.dumps(out, ensure_ascii=False, indent=1))
