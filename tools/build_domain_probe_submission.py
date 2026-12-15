#!/usr/bin/env python3
"""熱點域診斷：以 v5c 為基準，只保留灰階（或只保留偽彩色）IR 影像的熱點，其餘熱點改回正常。

這是定位錯誤來源的診斷，不是候選：偽彩色旗標由推論管線依影像本身自動判定（det_ir.json 的 raw.colored），
不讀任何答案、不逐例挑選。EO、所有框、物件順序與保留熱點的文字逐字不變。不推論、不上傳、不覆寫來源。
"""
import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from spkit.vlm_submission import finalize_candidate, load_json_strict, restrict_ir_hotspots

V5C_MD5 = 'a979faa6136919ce1daebede5cd9d4fa'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--domain', choices=('gray', 'pseudo_color'), required=True)
    ap.add_argument('--code-revision', required=True)
    a = ap.parse_args(); root = a.root.resolve()
    if a.out.exists(): raise FileExistsError(a.out)
    if not a.out.resolve().is_relative_to(root/'runs/submit'): raise ValueError('output must stay in runs/submit')
    v5c = root/'runs/submit/v5c'; kit = root/'data/evaluation_kit/author-kit_1012'
    files = {'v5c_submission': v5c/'submission.json', 'v5c_det_ir': v5c/'det_ir.json',
             'official_checker': kit/'make_submission.py', 'images': kit/'test_images.csv',
             'code:builder': Path(__file__).resolve(), 'code:assembly': Path(__file__).resolve().parents[1]/'src/spkit/vlm_submission.py'}
    inputs = {n: {'path': str(p), 'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for n, p in files.items()}
    if hashlib.md5(files['v5c_submission'].read_bytes()).hexdigest() != V5C_MD5: raise ValueError('v5c is not the recorded submission')
    reference = load_json_strict(files['v5c_submission'])
    raw = load_json_strict(files['v5c_det_ir'])['raw']
    ir_keys = {k for k in reference if k.startswith('test/IR/image/')}
    if set(raw) != ir_keys: raise ValueError('colored flags do not cover exactly the IR images')
    flags = {}
    for k, v in raw.items():
        c = v.get('colored')
        if type(c) is not bool: raise ValueError(f'missing colored flag: {k}')
        flags[k] = c
    keep = {k for k, c in flags.items() if c == (a.domain == 'pseudo_color')}
    candidate, audit = restrict_ir_hotspots(reference, keep)
    audit.update(domain_kept=a.domain, pseudo_color_images=sum(flags.values()), gray_images=len(flags) - sum(flags.values()),
                 counts={lab: sum(o['label'] == lab for objs in candidate.values() for o in objs) for lab in ('solar_panel', 'hotspot', 'crack')})
    with files['images'].open(encoding='utf-8-sig', newline='') as f:
        keys = [r['filename'].strip() for r in csv.DictReader(f)]
    if len(keys) != len(set(keys)) or set(keys) != set(candidate): raise ValueError('image coverage differs from the official list')
    candidate = {k: candidate[k] for k in keys}
    manifest = {'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'code_revision': a.code_revision,
                'inputs': inputs, 'audit': audit, 'role': 'diagnostic, not a candidate',
                'policy': {'base': 'v5c', 'kept': f'IR hotspots only on {a.domain} images (automatic colored flag from inference)',
                           'unchanged': 'EO objects, all geometry and order, kept hotspot reasons'},
                'limitations': ['Removing a whole domain can leave a GT cause category without any match, so F1_TEXT may drop to 0; read TIoU_hotspot.',
                                'Modules switched back to solar_panel can move the solar_panel score slightly.']}
    report = finalize_candidate(candidate, {'domain_kept': a.domain, 'kept_images': sorted(keep)}, manifest, a.out,
                                files['official_checker'], files['images'], score_filename='ir_domain_keep.json')
    print(json.dumps({'status': report['status'], 'kit_exit': report['kit_exit'], 'audit': audit, 'output': report['output']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
