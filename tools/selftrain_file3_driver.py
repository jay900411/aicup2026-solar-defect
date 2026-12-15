# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行（先跑過 selftrain_seg0.py --hard-negatives 與 selftrain_seg0_eval.py）。
# 11/11 第 3 份的新增熱點：runs/selftrain_seg0_r2/file3_candidates.json 的 290 個中，拿掉公開分數已證明大多是錯的三群
# （VLM 第 401–800 名、VLM 不同意的 CNN 低分帶、VLM 第 801–1200 名），只留 v9c 與「其他」。
# 成因句用 v5c 的組裝程式產生：EO 的裂縫狀態凍結在 v5c，和 v10 系列一致。先逐字重現 v5c，再確認除了新增的位置，IR 其餘逐字不變。
# 輸出 {positions, objects{key: {obj: 物件}}, counts}。只用測試影像推論與我們自己的預測，不讀任何標註。
import collections, hashlib, json, os, pathlib, sys

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/submit-3ba063d/src'))
from spkit.assemble import assemble
from spkit.vlm_submission import load_json_strict

V5C = ROOT/'runs/submit/v5c'
if hashlib.md5((V5C/'submission.json').read_bytes()).hexdigest() != 'a979faa6136919ce1daebede5cd9d4fa':
    raise SystemExit('v5c is not the recorded submission')
reference = load_json_strict(V5C/'submission.json')
det_ir_doc = load_json_strict(V5C/'det_ir.json'); det_ir = det_ir_doc['pred']
colored = {k: v['colored'] for k, v in det_ir_doc['raw'].items()}
cls_ir = load_json_strict(V5C/'cls_ir.json'); cls_eo = load_json_strict(V5C/'cls_eo.json')
det_eo = load_json_strict(V5C/'det_eo_base.json')['pred']; pdet_eo = load_json_strict(V5C/'pdet_eo_base.json')
sentences = load_json_strict(ROOT/'data/derived/canonical_sentences.json')
relhot = load_json_strict(ROOT/'runs/submit/v3/relhot_ir.json')
vlm = json.loads((ROOT/'runs/research_20261109/vlm_ir_full_out.json').read_text(encoding='utf-8'))['scores']


def strip(raw):
    return {k: [{f: v for f, v in o.items() if f != 'cat'} for o in objs] for k, objs in raw.items()}


base = dict(det_eo=det_eo, cls_eo=cls_eo, det_ir=det_ir, cls_ir=cls_ir, sentences=sentences, thr_hot=.05, thr_crack=.5,
            cat_mode='rule', round_coords=1, thr_det_crack=.5, rule_cls_ir=cls_ir, rule_thr_hot=.5)
if strip(assemble(pdet_eo=pdet_eo, **base)) != reference:
    raise SystemExit('cannot reproduce v5c from cached model outputs')

# 依 11/09 產製 v10 系列的同一版選帶程式（combo-b111890）重建三個要排除的群；先清掉已載入的舊版 spkit
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
for m in [m for m in list(sys.modules) if m == 'spkit' or m.startswith('spkit.')]:
    del sys.modules[m]
from spkit.ir_band_selection import anchor_threshold, select_band, select_vlm_band  # noqa: E402

chosen = lambda p: {(k, int(r['obj'])) for k, rows in p.items() for r in rows if r['p_det'] == 1.0}
t = anchor_threshold(det_ir, cls_ir, colored, vlm, quantile=0.2)
top = {cap: chosen(select_vlm_band(det_ir, cls_ir, relhot, colored, vlm, threshold=t, cnn_high=0.001, rel_max=0.5, cap=cap, min_size=100)[0])
       for cap in (400, 800, 1200)}
low = chosen(select_band(det_ir, cls_ir, relhot, colored, cnn_low=0.01, cnn_high=0.05)) | \
    chosen(select_band(det_ir, cls_ir, relhot, colored, cnn_low=0.001, cnn_high=0.01))
dis = {(k, i) for k, i in low if vlm[k][i] < t}
v9c = chosen(select_band(det_ir, cls_ir, relhot, colored, cnn_low=0.0, cnn_high=0.001, rel_min=0.5))
exclude = (top[800] - top[400]) | dis | (top[1200] - top[800])
cand = json.loads((ROOT/'runs/selftrain_seg0_r2/file3_candidates.json').read_text(encoding='utf-8'))
pos = [(k, int(i)) for k, i in cand['positions']]
keep = [(k, i) for k, i in pos if (k, i) not in exclude]
if any(reference[k][i]['label'] != 'solar_panel' for k, i in keep):
    raise SystemExit('a kept position is already an anomaly in v5c')
membership = collections.Counter('v9c' if ki in v9c else 'other' for ki in keep)
pdet_ir = {k: [{'obj': i, 'p_det': 1.0 if (k, i) in set(keep) else 0.0} for i in range(len(det_ir[k]))] for k in det_ir}
raw = assemble(pdet_eo=pdet_eo, pdet_ir=pdet_ir, thr_det_hot=.5, **base); cand_sub = strip(raw)
ir_keys = [k for k in det_ir]
diff = {(k, i) for k in ir_keys for i, (a, b) in enumerate(zip(reference[k], cand_sub[k])) if a != b}
if diff != set(keep) or any(cand_sub[k][i]['label'] != 'hotspot' for k, i in keep):
    raise SystemExit(f'IR changes ({len(diff)}) are not exactly the kept positions ({len(keep)})')
if any(cand_sub[k] != reference[k] for k in reference if k not in det_ir):
    raise SystemExit('EO changed')
objects = collections.defaultdict(dict)
for k, i in keep:
    objects[k][i] = cand_sub[k][i]
out = {'positions': sorted([k, i] for k, i in keep), 'objects': objects,
       'counts': {'from_290': len(pos), 'excluded': len(pos) - len(keep), 'kept': len(keep), 'membership': dict(membership),
                  'reasons': dict(collections.Counter(raw[k][i]['cat'] for k, i in keep))}}
sys.stdout.buffer.write(json.dumps(out, ensure_ascii=False).encode('utf-8'))
