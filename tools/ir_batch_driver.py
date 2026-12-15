# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行。可在本檔前面加一行 BATCH = 'runs/selftrain_seg0_r2/next_batch.json'。
# 讀評估器寫出的 {add, remove}：
#   (1) 用 v5c 的組裝程式替「加入」的位置產生熱點物件與成因句（EO 裂縫狀態凍結在 v5c；先逐字重現 v5c，並確認 IR 只有這些位置改變）；
#   (2) 把「拿掉」的位置依來源分成 v9d 與其他（CNN≥0.05、VLM 同意的低分帶、11/11 新增的 129 個）。
# 輸出 JSON 到 stdout。只用測試影像推論與我們自己的預測，不讀任何標註。
import collections, hashlib, json, os, pathlib, sys

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
BATCH = ROOT/(globals().get('BATCH') or 'runs/selftrain_seg0_r2/next_batch.json')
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
batch = json.loads(BATCH.read_text(encoding='utf-8'))
add = {(k, int(i)) for k, i in batch['add']}; rem = {(k, int(i)) for k, i in batch['remove']}
if add & rem or any(reference[k][i]['label'] != 'solar_panel' for k, i in add):
    raise SystemExit('add positions overlap removals or are already anomalies in v5c')
pdet_ir = {k: [{'obj': i, 'p_det': 1.0 if (k, i) in add else 0.0} for i in range(len(det_ir[k]))] for k in det_ir}
raw = assemble(pdet_eo=pdet_eo, pdet_ir=pdet_ir, thr_det_hot=.5, **base); cand = strip(raw)
diff = {(k, i) for k in det_ir for i, (a, b) in enumerate(zip(reference[k], cand[k])) if a != b}
if diff != add or any(cand[k][i]['label'] != 'hotspot' for k, i in add) or any(cand[k] != reference[k] for k in reference if k not in det_ir):
    raise SystemExit('IR changes are not exactly the add positions')
# 拿掉的來源：v9d＝VLM 前 400 名（11/09 同一版選帶程式）
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
for m in [m for m in list(sys.modules) if m == 'spkit' or m.startswith('spkit.')]:
    del sys.modules[m]
from spkit.ir_band_selection import anchor_threshold, select_vlm_band  # noqa: E402
t = anchor_threshold(det_ir, cls_ir, colored, vlm, quantile=0.2)
v9d = {(k, int(r['obj'])) for k, rows in select_vlm_band(det_ir, cls_ir, relhot, colored, vlm, threshold=t, cnn_high=0.001, rel_max=0.5,
                                                         cap=400, min_size=100)[0].items() for r in rows if r['p_det'] == 1.0}
objects = collections.defaultdict(dict)
for k, i in add:
    objects[k][i] = cand[k][i]
out = {'add': {'positions': sorted([k, i] for k, i in add), 'objects': objects},
       'remove_all': sorted([k, i] for k, i in rem), 'remove_v9d': sorted([k, i] for k, i in rem & v9d),
       'remove_high': sorted([k, i] for k, i in rem - v9d),
       'counts': {'add': len(add), 'remove': len(rem), 'remove_v9d': len(rem & v9d), 'remove_high': len(rem - v9d),
                  'add_reasons': dict(collections.Counter(raw[k][i]['cat'] for k, i in add))}}
sys.stdout.buffer.write(json.dumps(out, ensure_ascii=False).encode('utf-8'))
