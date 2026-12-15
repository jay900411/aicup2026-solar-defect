# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（只用 CPU）。
# 群內排序檢驗：挑熱點需要的是「同一群裡誰比較可能是真的」，9 群的平均命中率量不到這一點。
# 公開量測裡現成的群內對照（方向都已實測，不需要校準）：
#   1–3. CNN≥0.05／VLM 同意帶／11/11 的 129 個，各自扣掉 B 拿掉的 105 個（實測 0.18）之後的其餘 ＞ 被拿掉的那部分；
#   4.   A 加入的 100 個 ＞ A 拿掉的 v9d 216 個（淨增實測 +16.1，加入的命中率高很多）；
#   5.   11/11 的 129 個裡屬於 v9c 的 56 個（該批 0.445）＞ 其餘 v9c（v9c 整體 0.26）；
#   6.   VLM 同意帶（0.616）＞ VLM 不同意帶（0.189）（同一個舊 CNN 分數區間，靠 VLM 分開）。
# 每個對照算 AUC＝P(前者分數 ＞ 後者分數)；0.5＝分不開、越接近 1 越好。分數來源：norm=image 6 模型集成、第二圈、
# 舊 CNN（v3a）、第三輪自我訓練、VLM 零樣本。只用我們自己的預測與帶層級的公開量測，不讀任何標註。
import json, os, pathlib, sys
import numpy as np

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
from spkit.ir_band_selection import anchor_threshold, select_band, select_vlm_band  # noqa: E402

load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
seg0 = set(load(ROOT/'runs/selftrain_seg0_r2/summary.json')['fold_of_frame'])
det_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det = det_doc['pred']
colored = {k: v['colored'] for k, v in det_doc['raw'].items()}
cls = load(ROOT/'runs/submit/v5c/cls_ir.json'); rel_doc = load(ROOT/'runs/submit/v3/relhot_ir.json')
vlm = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']
v5c = load(ROOT/'runs/submit/v5c/submission.json')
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
c05 = {(k, i) for k in det for i, o in enumerate(v5c[k]) if o['label'] == 'hotspot' and colored[k]}
agree = low - dis
lg = lambda p: float(np.log(max(min(p, 1 - 1e-7), 1e-7) / (1 - max(min(p, 1 - 1e-7), 1e-7))))
SRC = {
    'norm_ens6': {(k, int(i)): float(v) for k, d in load(ROOT/'runs/research_20261112/scores_ens_seeds_e8e12.json').items() for i, v in d.items()},
    'selfdistill_r8': {(k, int(i)): lg(v) for k, d in load(ROOT/'runs/selftrain_seg0_r8_selfdistill/oof_scores.json').items() for i, v in d.items()},
    'old_cnn_v3a': {(k, int(o['obj'])): lg(o['p_cls'][1]) for k, rows in cls.items() if k in seg0 for o in rows},
    'selftrain_r6': {(k, int(i)): lg(v) for k, d in load(ROOT/'runs/selftrain_seg0_r6/oof_scores.json').items() for i, v in d.items()},
    'vlm_zero_shot': {(k, i): lg(vlm[k][i]) for k in seg0 for i in range(len(det[k]))},
}
for name, (path, kind) in (globals().get('EXTRA_SRC') or {}).items():  # 其他來源：{名稱: (分數檔, 'prob' 或 'logit')}
    d = load(ROOT/path)
    SRC[name] = {(k, int(i)): (lg(v) if kind == 'prob' else float(v)) for k, dd in d.items() for i, v in dd.items()}
PAIRS = {
    'c05_rest>c05_rm105': (c05 - rm105, c05 & rm105),
    'agree_rest>agree_rm105': (agree - rm105, agree & rm105),
    'st129_rest>st129_rm105': (st129 - rm105, st129 & rm105),
    'add100>rm216': (add100, rm216),
    'st129&v9c>v9c_rest': (st129 & v9c, v9c - st129),
    'agree>dis': (agree, dis),
}


def auc(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0 or len(b) == 0:
        return None
    allv = np.concatenate([a, b]); ranks = allv.argsort().argsort().astype(float) + 1
    return float((ranks[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


out = {'sizes': {n: [len(x & set(SRC['norm_ens6'])), len(y & set(SRC['norm_ens6']))] for n, (x, y) in PAIRS.items()}}
for s, sc in SRC.items():
    row = {}
    for n, (x, y) in PAIRS.items():
        a = [sc[ki] for ki in x if ki in sc]; b = [sc[ki] for ki in y if ki in sc]
        v = auc(a, b); row[n] = None if v is None else round(v, 3)
    vals = [v for v in row.values() if v is not None]
    row['mean_auc'] = round(float(np.mean(vals)), 3); row['min_auc'] = round(float(min(vals)), 3)
    out[s] = row
print(json.dumps(out, ensure_ascii=False, indent=1))
