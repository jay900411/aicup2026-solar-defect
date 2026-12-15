#!/usr/bin/env python3
"""v8：v5c ＋ relhot 每張影像 top-1（p_rel ≥ 0.3）熱點補強。只重組既有模型輸出，不推論、不上傳。

政策是 2026-11-06 預先登記的 v3 設定（k=1、門檻 0.3、裂縫成因規則只看 CNN≥0.5），只把 CNN 熱點門檻
維持 v5c 的 0.05，形成相對 v5c 的單一因素。先從快取逐字重組 v3 與 v5c；任一對不上即停止。
"""
import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from spkit.assemble import assemble
from spkit.vlm_submission import (_validate_classifier, audit_ir_additions, finalize_candidate,
                                  load_json_strict, select_relhot_top1)

PINNED_MD5 = {'v5c': 'a979faa6136919ce1daebede5cd9d4fa', 'v3': 'f49acf02e86844c1494479d9242b3131'}
PINNED_RELHOT_SHA256 = '7f40ab37d22495b7b86fb66bb2c00827cc6fbe4081278bdb9b9e4b64378da7f5'


def strip(raw):
    return {k: [{f: v for f, v in o.items() if f != 'cat'} for o in objs] for k, objs in raw.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--code-revision', required=True)
    a = ap.parse_args(); root = a.root.resolve()
    if a.out.exists(): raise FileExistsError(a.out)
    if not a.out.resolve().is_relative_to(root/'runs/submit'): raise ValueError('output must stay in runs/submit')
    v5c, v3 = root/'runs/submit/v5c', root/'runs/submit/v3'
    kit = root/'data/evaluation_kit/author-kit_1012'
    files = {'v5c_submission': v5c/'submission.json', 'v5c_args': v5c/'args.json', 'v5c_det_eo_base': v5c/'det_eo_base.json',
             'v5c_pdet_eo_base': v5c/'pdet_eo_base.json', 'v5c_det_ir': v5c/'det_ir.json', 'v5c_cls_eo': v5c/'cls_eo.json',
             'v5c_cls_ir': v5c/'cls_ir.json', 'v3_submission': v3/'submission.json', 'v3_args': v3/'args.json',
             'v3_det_eo': v3/'det_eo.json', 'v3_det_ir': v3/'det_ir.json', 'v3_cls_eo': v3/'cls_eo.json', 'v3_cls_ir': v3/'cls_ir.json',
             'relhot_scores': v3/'relhot_ir.json', 'relhot_model': root/'runs/relhot/relhot_IR_logreg_orig.pkl',
             'sentences': root/'data/derived/canonical_sentences.json',
             'official_checker': kit/'make_submission.py', 'images': kit/'test_images.csv',
             'code:builder': Path(__file__).resolve(), 'code:assembly': Path(__file__).resolve().parents[1]/'src/spkit/vlm_submission.py',
             'code:assemble': Path(__file__).resolve().parents[1]/'src/spkit/assemble.py'}
    inputs = {n: {'path': str(p), 'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for n, p in files.items()}
    for tag, md5 in PINNED_MD5.items():
        if hashlib.md5(files[f'{tag}_submission'].read_bytes()).hexdigest() != md5: raise ValueError(f'{tag} is not the recorded submission')
    if inputs['relhot_scores']['sha256'] != PINNED_RELHOT_SHA256: raise ValueError('relhot scores are not the recorded v3 cache')
    for name in ('det_ir', 'cls_ir', 'cls_eo'):
        if inputs[f'v5c_{name}']['sha256'] != inputs[f'v3_{name}']['sha256']: raise ValueError(f'v3/v5c {name} differ')
    A3, A5 = load_json_strict(files['v3_args']), load_json_strict(files['v5c_args'])
    if (A3.get('relhot_k'), A3.get('relhot_thr'), A3.get('thr_hotspot'), A3.get('rule_thr_hot')) != (1, .3, .1, .5): raise ValueError('v3 policy changed')
    if (A5.get('thr_hotspot'), A5.get('rule_thr_hot'), A5.get('base_labels'), A5.get('base_iou'), A5.get('relhot_ir')) != (.05, .5, 'crack', .3, None):
        raise ValueError('v5c policy changed')
    ignore = {'tag', 'thr_hotspot', 'relhot_ir', 'relhot_k', 'relhot_thr', 'base_sub', 'base_labels', 'base_iou'}
    # 較新的選項（如 diode_band_thr）在 v3 產製時尚不存在：缺少視同 None。
    if any(A3.get(k) != A5.get(k) for k in (set(A3) | set(A5)) - ignore): raise ValueError('v3 and v5c differ beyond the declared factors')
    load = lambda n: load_json_strict(files[n])
    det_ir, cls_ir, cls_eo = load('v5c_det_ir')['pred'], load('v5c_cls_ir'), load('v5c_cls_eo')
    det_eo_base, pdet_eo_base, det_eo_v3 = load('v5c_det_eo_base')['pred'], load('v5c_pdet_eo_base'), load('v3_det_eo')['pred']
    sentences = load('sentences')
    _validate_classifier(det_ir, cls_ir, 'IR classifier'); _validate_classifier(det_eo_base, cls_eo, 'EO classifier'); _validate_classifier(det_eo_v3, cls_eo, 'EO classifier v3')
    relhot = select_relhot_top1(det_ir, load('relhot_scores'), .3)
    common = dict(cls_eo=cls_eo, det_ir=det_ir, cls_ir=cls_ir, sentences=sentences, thr_crack=.5, cat_mode='rule',
                  round_coords=1, rule_cls_ir=cls_ir, rule_thr_hot=.5)
    if strip(assemble(det_eo=det_eo_v3, thr_hot=.1, pdet_ir=relhot, thr_det_hot=.5, **common)) != load('v3_submission'):
        raise ValueError('cannot reproduce v3 from its cached model outputs')
    reference = load('v5c_submission')
    v5c_args = dict(det_eo=det_eo_base, thr_hot=.05, pdet_eo=pdet_eo_base, thr_det_crack=.5, **common)
    if strip(assemble(**v5c_args)) != reference: raise ValueError('cannot reproduce v5c from its cached model outputs')
    candidate = strip(assemble(pdet_ir=relhot, thr_det_hot=.5, **v5c_args))
    audit = audit_ir_additions(reference, candidate)
    audit['relhot_selected'] = sum(r['p_det'] == 1.0 for rows in relhot.values() for r in rows)
    audit['relhot_already_cnn_hotspot'] = audit['relhot_selected'] - audit['added_hotspots']
    audit['counts'] = {lab: sum(o['label'] == lab for objs in candidate.values() for o in objs) for lab in ('solar_panel', 'hotspot', 'crack')}
    with files['images'].open(encoding='utf-8-sig', newline='') as f:
        keys = [r['filename'].strip() for r in csv.DictReader(f)]
    if len(keys) != len(set(keys)) or set(keys) != set(candidate): raise ValueError('image coverage differs from the official list')
    candidate = {k: candidate[k] for k in keys}
    manifest = {'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'code_revision': a.code_revision,
                'inputs': inputs, 'audit': audit, 'reproduced_exactly': ['v3', 'v5c'],
                'policy': {'base': 'v5c (CNN hotspot >= 0.05, baseline crack boxes, rule-mode reasons)',
                           'added': 'relhot logreg per-image top-1 with p_rel >= 0.3 (pre-registered 2026-11-06 for v3)',
                           'crack_reason_rule': 'CNN hotspot >= 0.5 only, so relhot candidates cannot flip crack depth',
                           'evidence': 'three-fold OOF pooled hotspot F1 0.4103 -> 0.5599 (A 0.00->0.88, B 0.82->0.84, C 0.07->0.03)'},
                'limitations': ['OOF evidence is grayscale-only; test segment 0 is pseudo-color where p99 features saturate.',
                                'Low-prevalence flights receive about one false positive per image (fold C).',
                                'Format and reproduction checks do not establish a higher public score.']}
    report = finalize_candidate(candidate, relhot, manifest, a.out, files['official_checker'], files['images'],
                                score_filename='pdet_ir_relhot_top1.json')
    print(json.dumps({'status': report['status'], 'kit_exit': report['kit_exit'], 'audit': audit, 'output': report['output']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
