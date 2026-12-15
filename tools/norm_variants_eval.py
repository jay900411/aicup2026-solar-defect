# 用法：在本機用 make_norm_variants_eval（job tmp）把 tools/seg0_score_eval.py 的原始碼嵌進來，經 stdin 送到 5090 執行（只用 CPU）。
# 研究迴圈第一圈的檢驗：把 norm=image 小模型的各個變體（第 4／8／12 輪、種子 0／1／2、加環境通道）各自與集成後的段 0 分數，
# 寫成 {影像鍵: {物件序: 熱點 logit}}（runs/research_20261112/scores_*.json，不覆寫），逐一跑同一份登記門檻的獨立檢驗，
# 最後印出比較表。集成＝各模型熱點機率的 logit 平均。只用我們自己的預測與帶層級的公開量測，不讀任何標註。
import contextlib, io, json, os, pathlib, sys
import numpy as np

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
RES = ROOT/'runs/research_20261112'
EVAL_SRC = globals()['EVAL_SRC']
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
seg0 = set(load(ROOT/'runs/selftrain_seg0_r2/summary.json')['fold_of_frame'])
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
MODELS = {'s0e4': 'cls_ir_norm_ep4.json', 's0e8': 'cls_ir_norm_ep8.json', 's0e12': 'cls_ir_norm_ep12.json',
          's1e8': 'cls_ir_norm_s1_ep8.json', 's1e12': 'cls_ir_norm_s1_ep12.json', 's2e8': 'cls_ir_norm_s2_ep8.json',
          's2e12': 'cls_ir_norm_s2_ep12.json', 'ctxe8': 'cls_ir_ctx_norm_ep8.json', 'ctxe12': 'cls_ir_ctx_norm_ep12.json'}
avail = {n: f for n, f in MODELS.items() if (RES/f).exists()}
P = {}
for n, f in avail.items():
    P[n] = {(k, int(o['obj'])): o['p_cls'][1] for k, rows in load(RES/f).items() if k in seg0 for o in rows}
keys = sorted(next(iter(P.values())))
CONFIGS = {'s0e8': ['s0e8'], 'ens_s0_e4e8e12': ['s0e4', 's0e8', 's0e12'], 'ens_seeds_e8': ['s0e8', 's1e8', 's2e8'],
           'ens_seeds_e8e12': ['s0e8', 's0e12', 's1e8', 's1e12', 's2e8', 's2e12'], 'ctxe8': ['ctxe8'], 'ctxe12': ['ctxe12'],
           'ens_seeds_ctx': ['s0e8', 's0e12', 's1e8', 's1e12', 's2e8', 's2e12', 'ctxe8', 'ctxe12']}
rows = []
for name, members in CONFIGS.items():
    if not all(m in P for m in members):
        rows.append({'config': name, 'skipped': 'missing ' + ','.join(m for m in members if m not in P)}); continue
    z = {ki: float(np.mean([lg(P[m][ki]) for m in members])) for ki in keys}
    out = RES/f'scores_{name}.json'
    if not out.exists():
        d = {}
        for (k, i), v in z.items():
            d.setdefault(k, {})[i] = round(v, 5)
        out.write_text(json.dumps(d), encoding='utf-8')
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(EVAL_SRC, {'SCORES': str(out.relative_to(ROOT)), 'KIND': 'logit', '__name__': '__eval__'})
    rep = json.loads(buf.getvalue()[buf.getvalue().index('{'):])
    fb = rep['from_B']
    rows.append({'config': name, 'spearman': rep['spearman'], 'max_loo': rep['max_loo'], 'worst': max(rep['loo_abs_err'], key=rep['loo_abs_err'].get),
                 'A_loo': rep['A_net_loo_err'], 'calib_ab': rep['calib_ab'], 'gain': fb['expected_total_gain_over_B'], 'add': fb['add'], 'rm': fb['remove'],
                 'bad_frac': round(fb['add_from_measured_bad'] / max(fb['add'], 1), 2), 'add_rate': fb['add_rate'], 'rm_rate': fb['remove_rate'],
                 'pass': rep['passes_registered_gate']})
for r in rows:
    print(json.dumps(r, ensure_ascii=False))
