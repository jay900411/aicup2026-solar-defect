# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行（只用 CPU），在 selftrain_seg0.py 跑完後。
# 照 docs/ops/submissions.md「2026-11-11 第 3 份」登記的把關條件與挑選規則：
#   把關：只看從沒進過偽標籤的三個帶（限段 0）：v9d（11/09 量到命中率 0.33）、v9c（0.26）、VLM 第 401–800 名（0.09）。
#         自我訓練分數（分折交叉）的 AUC(v9d 對 VLM 第 401–800 名) ≥0.6，而且三帶的平均分數排序要和命中率一致。
#   挑選：段 0、v11 沒判熱點的模組，依分數排序；K＝分數≥0.5 的個數，限制在 100–400。
# 候選位置寫到 <ROOT>/runs/selftrain_seg0_r1/file3_candidates.json（不覆寫）。只用測試影像推論與我們自己的預測，不讀任何標註。
import collections, json, os, pathlib, statistics, sys

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
from spkit.ir_band_selection import anchor_threshold, select_band, select_vlm_band

load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
# 第二版：在本檔前面加一行 RUN_DIR = 'runs/selftrain_seg0_r2'; LOW_REF = 'band3(未量)'（第二帶已進訓練，改用第三帶當低參考）
RUN = ROOT/(globals().get('RUN_DIR') or 'runs/selftrain_seg0_r1')
LOW_REF = globals().get('LOW_REF') or 'vlm2(0.09)'
oof = {k: {int(i): v for i, v in d.items()} for k, d in load(RUN/'oof_scores.json').items()}
det_ir_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det_ir = det_ir_doc['pred']
colored = {k: v['colored'] for k, v in det_ir_doc['raw'].items()}
cls_ir = load(ROOT/'runs/submit/v5c/cls_ir.json'); relhot = load(ROOT/'runs/submit/v3/relhot_ir.json')
vlm = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']
v10 = load(ROOT/'runs/submit/v10/submission.json')
cnn = {k: {int(o['obj']): o['p_cls'][1] for o in v} for k, v in cls_ir.items()}
seg0 = set(oof)


def chosen(p):
    return {(k, int(r['obj'])) for k, rows in p.items() for r in rows if r['p_det'] == 1.0}


t = anchor_threshold(det_ir, cls_ir, colored, vlm, quantile=0.2)
top400, _ = select_vlm_band(det_ir, cls_ir, relhot, colored, vlm, threshold=t, cnn_high=0.001, rel_max=0.5, cap=400, min_size=100)
top800, _ = select_vlm_band(det_ir, cls_ir, relhot, colored, vlm, threshold=t, cnn_high=0.001, rel_max=0.5, cap=800, min_size=100)
top1200, _ = select_vlm_band(det_ir, cls_ir, relhot, colored, vlm, threshold=t, cnn_high=0.001, rel_max=0.5, cap=1200, min_size=100)
bands_all = {
    'v9d(0.33)': chosen(top400), 'vlm2(0.09)': chosen(top800) - chosen(top400), 'band3(未量)': chosen(top1200) - chosen(top800),
    'v9c(0.26)': chosen(select_band(det_ir, cls_ir, relhot, colored, cnn_low=0.0, cnn_high=0.001, rel_min=0.5)),
    'v9a': chosen(select_band(det_ir, cls_ir, relhot, colored, cnn_low=0.01, cnn_high=0.05)),
    'v9b': chosen(select_band(det_ir, cls_ir, relhot, colored, cnn_low=0.001, cnn_high=0.01))}
low = bands_all['v9a'] | bands_all['v9b']
bands_all['dis(0.19)'] = {(k, i) for k, i in low if vlm[k][i] < t}
bands_all['agree(0.62,偽標籤正樣本)'] = low - bands_all['dis(0.19)']
v10_hot = {(k, i) for k in det_ir for i, o in enumerate(v10[k]) if o['label'] == 'hotspot'}
v11_hot = v10_hot - bands_all['dis(0.19)']
if len(bands_all['dis(0.19)']) != 128 or len(v11_hot) != 1226:
    raise SystemExit(f"band reconstruction mismatch: dis={len(bands_all['dis(0.19)'])} v11={len(v11_hot)}")
bands = {n: {ki for ki in s if ki[0] in seg0} for n, s in bands_all.items()}
score = lambda ki: oof[ki[0]][ki[1]]


def auc(pos, neg, f):
    ps, ns = [f(x) for x in pos], [f(x) for x in neg]
    if not ps or not ns:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in ps for n in ns)
    return round(wins / (len(ps) * len(ns)), 4)


report = {'vlm_anchor': t, 'bands_seg0': {n: {'n': len(s), 'mean_selftrain': round(statistics.mean(score(x) for x in s), 4) if s else None,
                                              'frac_ge_0.5': round(sum(score(x) >= 0.5 for x in s) / len(s), 3) if s else None}
                                          for n, s in bands.items()}}
base = lambda ki: cnn[ki[0]][ki[1]]
report['auc_v9d_vs_vlm2'] = {'selftrain': auc(bands['v9d(0.33)'], bands['vlm2(0.09)'], score), 'base_cnn': auc(bands['v9d(0.33)'], bands['vlm2(0.09)'], base)}
report['auc_v9c_vs_vlm2'] = {'selftrain': auc(bands['v9c(0.26)'], bands['vlm2(0.09)'], score), 'base_cnn': auc(bands['v9c(0.26)'], bands['vlm2(0.09)'], base)}
report['auc_agree_vs_dis(循環，僅供參考)'] = {'selftrain': auc(bands['agree(0.62,偽標籤正樣本)'], bands['dis(0.19)'], score),
                                          'base_cnn': auc(bands['agree(0.62,偽標籤正樣本)'], bands['dis(0.19)'], base)}
report[f'auc_v9d_vs_{LOW_REF}'] = {'selftrain': auc(bands['v9d(0.33)'], bands[LOW_REF], score), 'base_cnn': auc(bands['v9d(0.33)'], bands[LOW_REF], base)}
m = {n: report['bands_seg0'][n]['mean_selftrain'] for n in ('v9d(0.33)', 'v9c(0.26)', LOW_REF)}
gate_auc = (report[f'auc_v9d_vs_{LOW_REF}']['selftrain'] or 0) >= 0.6
gate_order = m['v9d(0.33)'] > m['v9c(0.26)'] > m[LOW_REF]
report['gate'] = {'low_reference': LOW_REF, 'auc_ok': gate_auc, 'order_ok': gate_order, 'pass': gate_auc and gate_order}
cands = sorted(((k, i) for k in seg0 for i in oof[k] if (k, i) not in v11_hot), key=lambda ki: (-score(ki), ki))
n05 = sum(score(ki) >= 0.5 for ki in cands)
K = max(100, min(400, n05))
sel = cands[:K]
member = collections.Counter(next((n for n in ('vlm2(0.09)', 'band3(未量)', 'v9c(0.26)', 'dis(0.19)') if ki in bands[n]), 'other') for ki in sel)
report['selection'] = {'candidates': len(cands), 'n_score_ge_0.5': n05, 'K': K, 'score_at_K': score(sel[-1]),
                       'membership': dict(member), 'vlm_median': round(statistics.median(vlm[k][i] for k, i in sel), 3),
                       'cnn_median': round(statistics.median(cnn[k][i] for k, i in sel), 5),
                       'images': len({k for k, _ in sel})}
out = RUN/'file3_candidates.json'
if report['gate']['pass']:
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    out.write_text(json.dumps({'K': K, 'positions': [[k, i] for k, i in sel], 'report': report}, ensure_ascii=False), encoding='utf-8')
    report['written'] = str(out.relative_to(ROOT))
print(json.dumps(report, ensure_ascii=False, indent=1))
