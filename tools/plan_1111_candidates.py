# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行（GPU 不用）。
# 11/11 量測候選的大小與風險，結果出來前先算好，明天照登記的規則挑：
#   (a) VLM 第三帶：和 v9d／vlm2 同一個候選池（偽彩色 ∧ CNN<0.001 ∧ relhot<0.5 ∧ VLM≥錨定門檻），VLM 排名第 801–1200 名。
#   (b) 灰階熱點的第二意見：v10 的灰階熱點中，強配方偵測器（每類各自保留，信心 ≥0.05）同意與不同意的數量、CNN 分數與成因句分布。
# 選帶沿用 11/09 產製 v10 系列的同一版程式（code_releases/combo-b111890）。只用測試影像推論與我們自己的預測，不讀任何標註。
import collections, json, os, pathlib, statistics, sys

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
from spkit.ir_band_selection import anchor_threshold, count_pdet, difference_pdet, select_vlm_band

load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
det_ir_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det_ir = det_ir_doc['pred']
colored = {k: v['colored'] for k, v in det_ir_doc['raw'].items()}
cls_ir = load(ROOT/'runs/submit/v5c/cls_ir.json'); relhot = load(ROOT/'runs/submit/v3/relhot_ir.json')
vlm = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']
v10 = load(ROOT/'runs/submit/v10/submission.json')
out = {}

# (a) VLM 第三帶
t = anchor_threshold(det_ir, cls_ir, colored, vlm, quantile=0.2)
tops, infos = {}, {}
for cap in (400, 800, 1200, 1600):
    tops[cap], infos[cap] = select_vlm_band(det_ir, cls_ir, relhot, colored, vlm, threshold=t, cnn_high=0.001, rel_max=0.5,
                                            cap=cap, min_size=1)


def chosen(p):
    return {(k, int(r['obj'])) for k, rows in p.items() for r in rows if r['p_det'] == 1.0}


def vlm_range(s):
    v = sorted(vlm[k][i] for k, i in s)
    return [round(v[0], 4), round(v[len(v) // 2], 4), round(v[-1], 4)] if v else None


v10_hot = {(k, i) for k in det_ir for i, o in enumerate(v10[k]) if o['label'] == 'hotspot'}
bands = {'v9d(1-400)': chosen(tops[400]), 'vlm2(401-800)': chosen(tops[800]) - chosen(tops[400]),
         'band3(801-1200)': chosen(tops[1200]) - chosen(tops[800]), 'band4(1201-1600)': chosen(tops[1600]) - chosen(tops[1200])}
out['vlm_anchor_threshold'] = t
out['vlm_bands'] = {n: {'n': len(s), 'vlm_min_median_max': vlm_range(s), 'overlap_v10': len(s & v10_hot),
                        'images': len({k for k, _ in s})} for n, s in bands.items()}
out['vlm_pool_info_cap1600'] = infos[1600]

# (b) 灰階第二意見
V = load(ROOT/'runs/research_20261110/joint_mc3_variants.json')['scores']
gray_hot = {(k, i) for k, i in v10_hot if not colored[k]}
cnn = lambda k, i: next(r['p_cls'][1] for r in cls_ir[k] if r['obj'] == i)
for name in ('IR_A_gray1280', 'IR_C_gray1600'):
    s = V[name]['IoU>=0.5']
    agree = {(k, i) for k, i in gray_hot if s[k][i] >= 0.05}
    dis = gray_hot - agree
    reasons = lambda S: dict(collections.Counter(v10[k][i]['reason'][:12] for k, i in S))
    out[f'gray_second_opinion|{name}'] = {
        'gray_hotspots': len(gray_hot), 'agree': len(agree), 'disagree': len(dis),
        'cnn_median_agree': round(statistics.median([cnn(k, i) for k, i in agree]), 4) if agree else None,
        'cnn_median_disagree': round(statistics.median([cnn(k, i) for k, i in dis]), 4) if dis else None,
        'images_disagree': len({k for k, _ in dis}), 'reasons_agree': reasons(agree), 'reasons_disagree': reasons(dis)}
both = {(k, i) for k, i in gray_hot if V['IR_A_gray1280']['IoU>=0.5'][k][i] >= 0.05 and V['IR_C_gray1600']['IoU>=0.5'][k][i] >= 0.05}
either = {(k, i) for k, i in gray_hot if V['IR_A_gray1280']['IoU>=0.5'][k][i] >= 0.05 or V['IR_C_gray1600']['IoU>=0.5'][k][i] >= 0.05}
out['gray_second_opinion|both_resolutions_agree'] = len(both)
out['gray_second_opinion|either_resolution_agrees'] = len(either)
out['all_hotspot_reasons_by_type'] = {
    typ: dict(collections.Counter(v10[k][i]['reason'][:12] for k, i in v10_hot if colored[k] == (typ == 'colored')))
    for typ in ('colored', 'gray')}
print(json.dumps(out, ensure_ascii=False, indent=1))
