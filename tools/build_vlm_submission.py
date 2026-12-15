#!/usr/bin/env python3
"""CPU 重組 v6，不重跑模型、不覆寫來源、不上傳。

python -I tools/build_vlm_submission.py --root <vision> --out <vision>/runs/submit/v6 --code-revision <commit>
固定：v3a + Qwen3-VL EO 原始分數，threshold 0.05、每圖 top-1、與 CNN 裂縫聯集。
"""
import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from spkit.vlm_submission import build_candidate, finalize_candidate, load_json_strict, restore_raw_scores


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--code-revision', required=True)
    a = ap.parse_args()
    root = a.root.resolve()
    base = root/'runs/submit/v3a'
    score_dir = root/'runs/vlm_probe/EO_test'
    kit = root/'data/evaluation_kit/author-kit_1012'
    if a.out.exists():
        raise FileExistsError(f'refusing to overwrite existing output: {a.out}')
    if not a.out.resolve().is_relative_to(root/'runs/submit'):
        raise ValueError('output must stay under the remote submission directory')
    files = {name: base/name for name in ('det_eo.json', 'det_ir.json', 'cls_eo.json', 'cls_ir.json', 'submission.json', 'args.json')}
    files.update({
        'scores': score_dir/'pdet_eo_vlm.json', 'raw_scores': score_dir/'zs.npy',
        'sentences': root/'data/derived/canonical_sentences.json',
        'images': kit/'test_images.csv', 'official_checker': kit/'make_submission.py',
        'inference_log': root/'logs/vlm_zs_full_test.log',
    })
    code_root = Path(__file__).resolve().parents[1]
    for name in ('tools/build_vlm_submission.py', 'tools/vlm_probe.py', 'scripts/remote/jobs/vlm_zs_full_test.ps1',
                 'src/spkit/vlm_submission.py', 'src/spkit/assemble.py', 'src/spkit/text/reason_rules.py'):
        files['code:'+name] = code_root/name
    inputs = {name: {'path': str(p.resolve()), 'bytes': p.stat().st_size, 'sha256': digest(p)} for name, p in files.items()}
    det_eo = load_json_strict(files['det_eo.json'])['pred']
    det_ir = load_json_strict(files['det_ir.json'])['pred']
    with files['images'].open(encoding='utf-8-sig', newline='') as f:
        keys = [row['filename'].strip() for row in csv.DictReader(f)]
    if len(keys) != len(set(keys)) or set(keys) != set(det_eo) | set(det_ir):
        raise ValueError('detection image keys differ from the complete official image list')
    if any('/EO/image/' not in k for k in det_eo) or any('/IR/image/' not in k for k in det_ir):
        raise ValueError('detection modality mismatch')
    scores = load_json_strict(files['scores'])
    import numpy as np
    raw = np.load(files['raw_scores'], allow_pickle=False)
    if raw.ndim != 1 or raw.dtype.kind != 'f':
        raise ValueError('VLM raw scores must be a one-dimensional floating-point array')
    scores = restore_raw_scores(det_eo, scores, raw.tolist())
    candidate, selected, audit = build_candidate(
        det_eo=det_eo, det_ir=det_ir, score_det=det_eo,
        cls_eo=load_json_strict(files['cls_eo.json']), cls_ir=load_json_strict(files['cls_ir.json']),
        sentences=load_json_strict(files['sentences']), baseline=load_json_strict(files['submission.json']),
        config=load_json_strict(files['args.json']), scores=scores, threshold=.05, top_k=1,
    )
    # 舊推論沒有原生 provenance。此處建立事後來源快照，不能偽稱是推論時寫下的 hash。
    manifest = {
        'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'code_revision': a.code_revision, 'inputs': inputs,
        'policy': {'model': 'Qwen/Qwen3-VL-8B-Instruct', 'threshold': .05, 'top_k': 1,
                   'tie_break': 'lower object id', 'score_precision': 'original zs.npy float32',
                   'base': 'v3a', 'merge': 'CNN crack OR selected VLM crack',
                   'ir_classifier': 'reuse original v3a probabilities; do not rerun'},
        'provenance_limit': 'Retrospective input snapshot. Original VLM inference did not save its input hash; '
                            'source is supported by archived job, log path and raw/JSON agreement, not an inference-time hash.',
        'audit': audit,
    }
    # 順序與官方清單相同；不能用補空影像掩蓋缺資料。
    candidate = {k: candidate[k] for k in keys}
    result = finalize_candidate(candidate, selected, manifest, a.out, files['official_checker'], files['images'])
    print(json.dumps({'status': result['status'], 'output_dir': str(a.out), 'kit_exit': result['kit_exit'],
                      'audit': audit, 'output': result['output']}, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
