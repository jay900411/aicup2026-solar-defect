# 用法：依序串接 src/spkit/ir_band_selection.py、定義 VLM_SCORES（{IR 影像鍵: [每個物件的分數]}）的一行、本檔，
# 經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行。只讀 D:；候選 JSON 由 stdout 傳回本機。
# 11/10 計畫（docs/ops/submissions.md「2026-11-10 建議上傳」，在結果出來前寫定）：
#   v10                 ＝ v5c ＋ v9a ＋ v9b ＋ v9d
#   v10_vlm2            ＝ v10 ＋ 同一批候選中 VLM 排名第 401–800 名（量 VLM 的準確率隨分數下降多快）
#   v10_vlm_gate_relhot ＝ v10 ＋（v9c ∩ VLM≥t）（量 VLM 替相對溫度模型把關的效果）
# 11/09 修訂：v9c ∩ VLM≥t 只有 86 個，低於事先定的 100 個下限，依規則不交（保留在輸出中當紀錄）。
#   第三份改為：
#   v10_vlm_gate_cnn    ＝ v10 拿掉 CNN 低分帶（v9a＋v9b）裡 VLM 不同意（<t）的模組（量 VLM 替 CNN 把關的效果）
# 先逐一重現 v9 四帶的數量（137／272／243／400），並確認各帶兩兩互斥，才組裝候選。
import csv
import hashlib
import json
import os
import pathlib
import sys

# 資料根目錄：環境變數 SP_ROOT；沒設時由直譯器位置推回（<ROOT>\envs\py311\python.exe → <ROOT>）。
ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
if not (ROOT/'data').is_dir():
    raise SystemExit(f'找不到資料根目錄（{ROOT} 底下沒有 data）：請設定 SP_ROOT')
sys.path.insert(0, str(ROOT/'code_releases/submit-3ba063d/src'))
from spkit.assemble import assemble
from spkit.vlm_submission import _validate_classifier, audit_ir_additions, load_json_strict

V5C = ROOT/'runs/submit/v5c'
RELHOT = ROOT/'runs/submit/v3/relhot_ir.json'
if hashlib.md5((V5C/'submission.json').read_bytes()).hexdigest() != 'a979faa6136919ce1daebede5cd9d4fa':
    raise SystemExit('v5c is not the recorded submission')
if hashlib.sha256(RELHOT.read_bytes()).hexdigest() != '7f40ab37d22495b7b86fb66bb2c00827cc6fbe4081278bdb9b9e4b64378da7f5':
    raise SystemExit('relhot scores are not the recorded cache')
reference = load_json_strict(V5C/'submission.json')
det_ir_doc = load_json_strict(V5C/'det_ir.json'); det_ir = det_ir_doc['pred']
colored = {k: v['colored'] for k, v in det_ir_doc['raw'].items()}
cls_ir = load_json_strict(V5C/'cls_ir.json'); cls_eo = load_json_strict(V5C/'cls_eo.json')
det_eo = load_json_strict(V5C/'det_eo_base.json')['pred']; pdet_eo = load_json_strict(V5C/'pdet_eo_base.json')
relhot = load_json_strict(RELHOT); sentences = load_json_strict(ROOT/'data/derived/canonical_sentences.json')
_validate_classifier(det_ir, cls_ir, 'IR classifier'); _validate_classifier(det_eo, cls_eo, 'EO classifier')
with open(ROOT/'data/evaluation_kit/author-kit_1012/test_images.csv', encoding='utf-8-sig', newline='') as f:
    keys = [row['filename'].strip() for row in csv.DictReader(f)]
if len(keys) != len(set(keys)) or set(keys) != set(reference):
    raise SystemExit('official image list does not match v5c')


def strip(raw):
    return {k: [{f: v for f, v in o.items() if f != 'cat'} for o in objs] for k, objs in raw.items()}


base = dict(det_eo=det_eo, cls_eo=cls_eo, det_ir=det_ir, cls_ir=cls_ir, sentences=sentences, thr_hot=.05, thr_crack=.5,
            cat_mode='rule', round_coords=1, pdet_eo=pdet_eo, thr_det_crack=.5, rule_cls_ir=cls_ir, rule_thr_hot=.5)
if strip(assemble(**base)) != reference:
    raise SystemExit('cannot reproduce v5c from cached model outputs')

t = anchor_threshold(det_ir, cls_ir, colored, VLM_SCORES, quantile=0.2)
bands = {
    'v9a': select_band(det_ir, cls_ir, relhot, colored, cnn_low=0.01, cnn_high=0.05),
    'v9b': select_band(det_ir, cls_ir, relhot, colored, cnn_low=0.001, cnn_high=0.01),
    'v9c': select_band(det_ir, cls_ir, relhot, colored, cnn_low=0.0, cnn_high=0.001, rel_min=0.5),
}
bands['v9d'], info_v9d = select_vlm_band(det_ir, cls_ir, relhot, colored, VLM_SCORES, threshold=t,
                                         cnn_high=0.001, rel_max=0.5, cap=400, min_size=100)
top800, info_top800 = select_vlm_band(det_ir, cls_ir, relhot, colored, VLM_SCORES, threshold=t,
                                      cnn_high=0.001, rel_max=0.5, cap=800, min_size=100)
bands['vlm2'] = difference_pdet(top800, bands['v9d'])
bands['gate_relhot'] = gate_pdet(bands['v9c'], VLM_SCORES, t)
counts = {name: count_pdet(p) for name, p in bands.items()}
if [counts[n] for n in ('v9a', 'v9b', 'v9c', 'v9d')] != [137, 272, 243, 400]:
    raise SystemExit(f'bands do not reproduce v9: {counts}')
assert_disjoint({n: bands[n] for n in ('v9a', 'v9b', 'v9c', 'v9d', 'vlm2')})
assert_disjoint({n: bands[n] for n in ('v9a', 'v9b', 'v9d', 'vlm2', 'gate_relhot')})
# CNN 低分帶裡 VLM 也同意（≥t）的部分：v10_vlm_gate_cnn 只保留這些。
bands['v9a_vlm_agree'] = gate_pdet(bands['v9a'], VLM_SCORES, t)
bands['v9b_vlm_agree'] = gate_pdet(bands['v9b'], VLM_SCORES, t)
counts['v9a_vlm_agree'] = count_pdet(bands['v9a_vlm_agree'])
counts['v9b_vlm_agree'] = count_pdet(bands['v9b_vlm_agree'])

plans = {
    'v10': ('v9a', 'v9b', 'v9d'),
    'v10_vlm2': ('v9a', 'v9b', 'v9d', 'vlm2'),
    'v10_vlm_gate_relhot': ('v9a', 'v9b', 'v9d', 'gate_relhot'),
    'v10_vlm_gate_cnn': ('v9a_vlm_agree', 'v9b_vlm_agree', 'v9d'),
}
out = {'threshold': t, 'counts': counts, 'info_v9d': info_v9d, 'info_top800': info_top800, 'candidates': {}}
for name, parts in plans.items():
    cand = strip(assemble(pdet_ir=union_pdet(*(bands[p] for p in parts)), thr_det_hot=.5, **base))
    out['candidates'][name] = {'parts': list(parts), 'audit': audit_ir_additions(reference, cand),
                               'submission': {k: cand[k] for k in keys}}
sys.stdout.buffer.write(json.dumps(out, ensure_ascii=False, allow_nan=False).encode('utf-8'))
