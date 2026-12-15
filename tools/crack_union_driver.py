# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行（先跑過 tools/joint_mc_test_scores.py 與 joint_mc_variants.py）。
# 11/10 修訂（docs/ops/submissions.md「2026-11-10 修訂」，在結果出來前登記）：產生三組裂縫集合 A ⊆ B ⊆ C 的 EO 輸出。
#   A＝1280、每框只留最高分類別、≥0.25 的「只有偵測器判」；B＝A ∪ 1600、每類各自保留、≥0.7；C＝A ∪ 1600、每類各自保留、≥0.25。
#   「只有偵測器判」＝不在 v5c 已有的裂縫（baseline 標記＋CNN）之中。
# 先逐字重現 v5c；EO 以 baseline 標記 ∪ 該組集合當作 pdet_eo 組裝，只回傳 EO 影像的物件（IR 部分由本機從原檔逐字照抄）。
import collections, csv, hashlib, json, os, pathlib, sys

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
if not (ROOT/'data').is_dir():
    raise SystemExit(f'找不到資料根目錄（{ROOT} 底下沒有 data）：請設定 SP_ROOT')
sys.path.insert(0, str(ROOT/'code_releases/submit-3ba063d/src'))
from spkit.assemble import assemble
from spkit.vlm_submission import _validate_classifier, load_json_strict

V5C = ROOT/'runs/submit/v5c'
if hashlib.md5((V5C/'submission.json').read_bytes()).hexdigest() != 'a979faa6136919ce1daebede5cd9d4fa':
    raise SystemExit('v5c is not the recorded submission')
reference = load_json_strict(V5C/'submission.json')
det_ir_doc = load_json_strict(V5C/'det_ir.json'); det_ir = det_ir_doc['pred']
cls_ir = load_json_strict(V5C/'cls_ir.json'); cls_eo = load_json_strict(V5C/'cls_eo.json')
det_eo = load_json_strict(V5C/'det_eo_base.json')['pred']; pdet_eo = load_json_strict(V5C/'pdet_eo_base.json')
sentences = load_json_strict(ROOT/'data/derived/canonical_sentences.json')
_validate_classifier(det_ir, cls_ir, 'IR classifier'); _validate_classifier(det_eo, cls_eo, 'EO classifier')
with open(ROOT/'data/evaluation_kit/author-kit_1012/test_images.csv', encoding='utf-8-sig', newline='') as f:
    keys = [row['filename'].strip() for row in csv.DictReader(f)]


def strip(raw):
    return {k: [{f: v for f, v in o.items() if f != 'cat'} for o in objs] for k, objs in raw.items()}


base = dict(det_eo=det_eo, cls_eo=cls_eo, det_ir=det_ir, cls_ir=cls_ir, sentences=sentences, thr_hot=.05, thr_crack=.5,
            cat_mode='rule', round_coords=1, thr_det_crack=.5, rule_cls_ir=cls_ir, rule_thr_hot=.5)
if strip(assemble(pdet_eo=pdet_eo, **base)) != reference:
    raise SystemExit('cannot reproduce v5c from cached model outputs')
J = json.loads((ROOT/'runs/research_20261110/joint_mc3_test_scores.json').read_text(encoding='utf-8'))['scores']
V = json.loads((ROOT/'runs/research_20261110/joint_mc3_variants.json').read_text(encoding='utf-8'))['scores']['EO_1600']['IoU>=0.5']
existing = {(k, i) for k in det_eo for i, o in enumerate(reference[k]) if o['label'] == 'crack'}
A = {(k, i) for k in det_eo for i, v in enumerate(J['argmax'][k]) if v >= 0.25} - existing
hi = {(k, i) for k in det_eo for i, v in enumerate(V[k]) if v >= 0.7} - existing
lo = {(k, i) for k in det_eo for i, v in enumerate(V[k]) if v >= 0.25} - existing
sets = {'A': A, 'B': A | hi, 'C': A | lo}
if not (sets['A'] <= sets['B'] <= sets['C']):
    raise SystemExit('crack sets are not nested')
eo_keys = [k for k in keys if k in det_eo]
if len(eo_keys) != len(det_eo):
    raise SystemExit('EO detections do not match the test image list')
seg_of = {}
for sg in json.loads((ROOT/'runs/explore/test_segments.json').read_text(encoding='utf-8')):
    for fr in sg['frames']:
        seg_of[fr] = str(sg['seg']) if sg['seg'] < 8 else 'other'
out = {'sizes': {n: len(s) for n, s in sets.items()}, 'existing_cracks': len(existing), 'stats': {}, 'eo': {}, 'sets': {}}
for name, s in sets.items():
    union = {k: [{'obj': r['obj'], 'p_det': 1.0 if (r['p_det'] == 1.0 or (k, int(r['obj'])) in s) else 0.0} for r in rows]
             for k, rows in pdet_eo.items()}
    for k in det_eo:
        union.setdefault(k, [{'obj': i, 'p_det': 1.0 if (k, i) in s else 0.0} for i in range(len(det_eo[k]))])
    raw = assemble(pdet_eo=union, **base); cand = strip(raw)
    if any(len(reference[k]) != len(cand[k]) for k in eo_keys):
        raise SystemExit(f'set {name}: module count changed')
    diff = {(k, i) for k in eo_keys for i, (a, b) in enumerate(zip(reference[k], cand[k])) if a != b}
    if diff != s:
        raise SystemExit(f'set {name}: EO changes ({len(diff)}) are not exactly the crack set ({len(s)})')
    if any(reference[k][i]['label'] != 'solar_panel' or cand[k][i]['label'] != 'crack' for k, i in s):
        raise SystemExit(f'set {name}: an added module is not solar_panel -> crack')
    out['stats'][name] = {'segments': dict(sorted(collections.Counter(seg_of.get(pathlib.Path(k).stem, '?') for k, _ in s).items())),
                          'reasons': dict(collections.Counter(raw[k][i]['cat'] for k, i in s))}
    out['eo'][name] = {k: cand[k] for k in eo_keys}
    out['sets'][name] = sorted([k, i] for k, i in s)
sys.stdout.buffer.write(json.dumps(out, ensure_ascii=False, allow_nan=False).encode('utf-8'))
