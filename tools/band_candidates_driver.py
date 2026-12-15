# 用法：把本檔接在 src/spkit/ir_band_selection.py 之後，經 stdin 送到 5090 以 `python -I -B -X utf8 -` 執行。
# 全程只讀 D:（D: 磁碟 2026-11-07 起寫入失敗）：在記憶體重組 v5c 等值後，加上三個互斥的偽彩色熱點測量帶，
# 候選 JSON 由 stdout 傳回本機；本機再做官方格式檢查。不推論、不寫檔、不上傳。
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
    raise SystemExit('official image list mismatch')


def strip(raw):
    return {k: [{f: v for f, v in o.items() if f != 'cat'} for o in objs] for k, objs in raw.items()}


base = dict(det_eo=det_eo, cls_eo=cls_eo, det_ir=det_ir, cls_ir=cls_ir, sentences=sentences, thr_hot=.05, thr_crack=.5,
            cat_mode='rule', round_coords=1, pdet_eo=pdet_eo, thr_det_crack=.5, rule_cls_ir=cls_ir, rule_thr_hot=.5)
if strip(assemble(**base)) != reference:
    raise SystemExit('cannot reproduce v5c from cached model outputs')
VARIANTS = {'v9a': dict(cnn_low=0.01, cnn_high=0.05),
            'v9b': dict(cnn_low=0.001, cnn_high=0.01),
            'v9c': dict(cnn_low=0.0, cnn_high=0.001, rel_min=0.5)}
out = {}
for name, policy in VARIANTS.items():
    pdet = select_band(det_ir, cls_ir, relhot, colored, **policy)
    candidate = strip(assemble(pdet_ir=pdet, thr_det_hot=.5, **base))
    audit = audit_ir_additions(reference, candidate)
    out[name] = {'policy': policy, 'selected': sum(r['p_det'] == 1.0 for rows in pdet.values() for r in rows),
                 'audit': audit, 'submission': {k: candidate[k] for k in keys}}
sys.stdout.buffer.write(json.dumps(out, ensure_ascii=False, allow_nan=False).encode('utf-8'))
