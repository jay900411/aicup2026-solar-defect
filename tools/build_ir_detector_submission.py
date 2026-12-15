#!/usr/bin/env python3
"""固定 v5c EO，將 v5 的 IR 異常判定改為 baseline-only；只重組真實模型快取。

不訓練、不重新推論、不改來源、不上傳。輸出路徑必須是遠端 runs/submit 下的新目錄。
"""
import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'src'))
from spkit.vlm_submission import build_ir_detector_candidate,finalize_candidate,load_json_strict


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--code-revision',required=True)
    a=ap.parse_args(); root=a.root.resolve(); code=HERE.parent
    if a.out.exists(): raise FileExistsError(a.out)
    if not a.out.resolve().is_relative_to(root/'runs/submit'):
        raise ValueError('output must remain in the remote submission directory')
    union_dir=root/'runs/submit/v5'; ref_dir=root/'runs/submit/v5c'
    kit=root/'data/evaluation_kit/author-kit_1012'
    files={'union':union_dir/'submission.json','reference':ref_dir/'submission.json',
           'union_args':union_dir/'args.json','reference_args':ref_dir/'args.json',
           'det_original':union_dir/'det_ir.json','det_merged':union_dir/'det_ir_base.json',
           'baseline_scores':union_dir/'pdet_ir_base.json','baseline_predictions':root/'runs/baseline_ref/submission.json',
           'official_checker':kit/'make_submission.py','images':kit/'test_images.csv',
           'code:builder':Path(__file__).resolve(),'code:merge':HERE/'merge_baseline_det.py',
           'code:assembly':code/'src/spkit/vlm_submission.py'}
    inputs={name:{'path':str(path),'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()} for name,path in files.items()}
    for name,expected in {'union':'b38a9bb4411bff3826e7768ccd57a4f7','reference':'a979faa6136919ce1daebede5cd9d4fa',
                          'baseline_predictions':'3027aa6d6cf8c42ea3e0a78138a05359'}.items():
        if hashlib.md5(files[name].read_bytes()).hexdigest()!=expected:
            raise ValueError(f'{name} is not the recorded reference file')
    union_args=load_json_strict(files['union_args']); ref_args=load_json_strict(files['reference_args'])
    if union_args.get('base_labels')!='crack,hotspot' or ref_args.get('base_labels')!='crack':
        raise ValueError('unexpected source policies')
    if {k:v for k,v in union_args.items() if k not in ('tag','base_labels')}!={k:v for k,v in ref_args.items() if k not in ('tag','base_labels')}:
        raise ValueError('source policies differ beyond the baseline IR branch')
    if union_args.get('base_iou')!=.3: raise ValueError('baseline mapping threshold changed')
    reference=load_json_strict(files['reference']); union=load_json_strict(files['union'])
    det=load_json_strict(files['det_merged'])['pred']; scores=load_json_strict(files['baseline_scores'])
    with files['images'].open(encoding='utf-8-sig',newline='') as f:
        keys=[r['filename'].strip() for r in csv.DictReader(f)]
    if len(keys)!=len(set(keys)) or set(keys)!=set(reference) or set(keys)!=set(union):
        raise ValueError('reference image coverage differs from the official list')
    # 重新用相同幾何映射生成 flags，而非只相信既有 pdet 檔名。
    with tempfile.TemporaryDirectory(prefix='ir-detector-replay-',dir=root/'cache/tmp') as temporary:
        replay=Path(temporary)
        cmd=[sys.executable,'-I','-X','utf8',str(files['code:merge']),'--det',str(files['det_original']),
             '--base',str(files['baseline_predictions']),'--label','hotspot','--iou','0.3',
             '--out-det',str(replay/'det.json'),'--out-pdet',str(replay/'pdet.json')]
        result=subprocess.run(cmd,cwd=code,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=120)
        if result.returncode: raise RuntimeError(f'baseline mapping replay failed: {result.stderr}')
        if load_json_strict(replay/'det.json')['pred']!=det or load_json_strict(replay/'pdet.json')!=scores:
            raise ValueError('cached baseline mapping does not match its recorded sources')
        replay_log=result.stdout+'\n'+result.stderr
    candidate,audit=build_ir_detector_candidate(reference=reference,union=union,det_ir=det,baseline_scores=scores)
    candidate={key:candidate[key] for key in keys}
    manifest={'created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'code_revision':a.code_revision,
              'inputs':inputs,'audit':audit,'mapping_replay_log':replay_log,
              'policy':{'eo':'v5c object-equivalent labels, points and reasons','ir_anomaly_source':'official PRB-FPN baseline only, same IoU 0.3 mapping as v5',
                        'geometry':'identical to v5, including its unmatched baseline objects',
                        'reasons':'retained hotspot reasons and every EO reason copied unchanged from verified v5/v5c',
                        'cnn_role':'removed as an IR anomaly-label source; legacy reason information remains shared'},
              'limitations':['Not a VLM result.','No honest group-heldout performance is claimed for supplied baseline weights.',
                             'Format and reproducibility checks do not establish higher competition score.']}
    report=finalize_candidate(candidate,scores,manifest,a.out,files['official_checker'],files['images'],
                              score_filename='pdet_ir_baseline.json')
    print(json.dumps({'status':report['status'],'kit_exit':report['kit_exit'],'audit':audit,'output':report['output']},ensure_ascii=False),flush=True)


if __name__=='__main__': main()
