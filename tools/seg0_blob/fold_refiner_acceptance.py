"""#208：在資料主機經正式入口驗四折 + 故障注入。只做 CPU 抽樣；即使負對照意外放行也不提供 GPU。
用法：python -I -B fold_refiner_acceptance.py --release <已上架的子資料夾名> --bundle-sha <本機預先記下的雜湊> [--save]
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pack(obj):
    return json.dumps(obj,separators=(',',':'),sort_keys=True).encode('utf-8')


def require(ok,msg):
    if not ok: raise ValueError(msg)


def run(name, bundle_sha, save=False):
    require(re.fullmatch(r'fold208-[a-f0-9]{12}',name) and name=='fold208-'+bundle_sha[:12],'wrong isolated release name')
    root=Path(sys.executable).parents[2]; release=root/'code_releases'/name; store=root/'runs/research_20261202'
    raw=(release/'bundle.json').read_bytes(); require(sha(raw)==bundle_sha,'release index mismatch')
    hashes=json.loads(raw); require(set(hashes)=={'gan_refine_fold.py','seg0_frames.json','fold_refiner_source.py','paired_source_split.py'},'unexpected declared files')
    require({p.name for p in release.iterdir()}==set(hashes)|{'bundle.json'},'extra/missing files in isolated release')
    for p,h in hashes.items(): require(sha((release/p).read_bytes())==h,'wrong release file: '+p)
    source=store/'paired_source_folds_G01_G02_G03_G04_v1.json'; doc=json.loads(source.read_bytes()); env=os.environ|{'CUDA_VISIBLE_DEVICES':''}
    valid={}; rejected={}
    def invoke(fold, receipt, tag, error=None, train=False):
        mode=['--train','--smoke','1','--bs','1'] if train else ['--audit-source']
        cmd=[sys.executable,'-I','-B','-X','utf8',str(release/'gan_refine_fold.py'),'--cfg','g1',*mode,'--fold',fold,'--receipt',str(receipt)]
        p=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8',errors='replace',env=env)
        if error:
            last=(p.stderr.rstrip().splitlines() or [''])[ -1]
            require(p.returncode!=0 and last=='ValueError: '+error, f'{tag}: wrong rejection, rc={p.returncode} {last}')
            rejected[tag]=error; print(json.dumps({'case':tag,'rejected':error}),flush=True); return
        require(p.returncode==0,f'{tag}: valid input rejected: '+p.stderr[-600:]); r=json.loads(p.stdout)
        f=doc['folds'][fold]; require(r['mode']=='audit-source' and r['held_flight']==fold and r['train_idx_sha256']==f['train_idx_sha256'] and
            r['eval_original_idx_sha256']==f['eval_original_idx_sha256'] and r['receipt_sha256']==sha(source.read_bytes()) and r['rows']==len(f['train_idx']) and
            len(r['draws'])==3 and all(d['n']==32 for d in r['draws']), f'{tag}: final receipt mismatch')
        valid[fold]=r; print(json.dumps({'case':tag,'rows':r['rows'],'tensor_sha256':r['source_tensor_sha256'],'draws_checked':len(r['draws'])}),flush=True)
    for fold in ('G01','G02','G03','G04'): invoke(fold,source,'valid_'+fold)
    # G01 確實有合成背景。用收據中的實拍前綴界線和成員集合取得一個應留、另一個應擋的合成列。
    # 前綴數另由清單的 group 欄得出，不假設手填的索引。
    import csv
    with (root/'runs/synth_keep/aicup_synth/merged2f_s61/manifest_IR.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    fs=doc['folds']['G01']; keep=set(fs['train_idx']); val=set(fs['eval_original_idx'])
    leave_syn=next(i for i,r in enumerate(rows) if r['group']=='EXT' and i not in keep)
    other_syn=next(i for i,r in enumerate(rows) if r['group']=='EXT' and i in keep)
    other_real=next(i for i,r in enumerate(rows) if i in keep and r['group']!='EXT' and int(r['obj'])%2==0)
    out=root/'runs/synth_keep/aicup_synth/gan2f_source_folds/G01/smoke_1_b1'; had=out.exists()
    require(not had,'negative training path already exists; refusing to touch it')
    with tempfile.TemporaryDirectory(prefix='intake_checks_',dir=store) as temp:
        for tag,k,ids,error,train in [
            ('same_count_wrong_synthetic_donor','train_idx',sorted((keep-{other_syn})|{leave_syn}),'train_idx membership mismatch',False),
            ('empty_train','train_idx',[],'train_idx empty or invalid',False),
            ('same_count_wrong_exam','eval_original_idx',sorted((val-{min(val)})|{other_real}),'eval_original_idx membership mismatch',False),
            ('training_mode_wrong_synthetic_donor','train_idx',sorted((keep-{other_syn})|{leave_syn}),'train_idx membership mismatch',True),
        ]:
            bad=doc|{'folds':doc['folds']|{'G01':fs|{k:ids,k+'_sha256':sha(pack(ids))}}}
            p=Path(temp)/(tag+'.json'); p.write_bytes(pack(bad)); invoke('G01',p,tag,error,train)
    require(not out.exists(),'negative check made a training output directory')
    report={'bundle_sha256':bundle_sha,'input_receipt_sha256':sha(source.read_bytes()),'positive':valid,'rejections':rejected,'negative_train_output':False}
    if save:
        dest=store/(name+'_source_acceptance.json'); raw=pack(report)
        if dest.exists(): require(dest.read_bytes()==raw,'existing acceptance differs; refusing overwrite')
        else:
            with dest.open('xb') as f: f.write(raw)
        require(dest.read_bytes()==raw,'acceptance readback mismatch'); print(json.dumps({'saved':dest.name,'sha256':sha(raw)}),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--release',required=True); ap.add_argument('--bundle-sha',required=True); ap.add_argument('--save',action='store_true')
    a=ap.parse_args(); run(a.release,a.bundle_sha,a.save)
