"""#208：以現存、未修改的正式 classify_crops.py 補交叉表缺的一格（舊分類器 × g1 評估圖）。
用法：在資料主機環境 python -I -B hotspot_input_cross.py；僅官方訓練資料。自建的小型切片放資料碟暫存並在退出清除。
"""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy.stats import rankdata


def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def gpu_mib():
    line = subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.total','--format=csv,noheader,nounits'],text=True).splitlines()[0]
    return tuple(map(int,line.split(',')))


def official(entry, weight, cropdir, out, previous_peak):
    used, total = gpu_mib()
    # 先 8 對，再 32 對，再 128 對（正式入口一次至多 256 張），量的是整卡占用變化，含其他程序；不把它當模型精確用量。
    check(total-used > max(2048, 2*previous_peak+1024), 'headroom changed; stop before next model')
    child = subprocess.Popen([sys.executable,'-B','-X','utf8',str(entry),'--weights',str(weight),'--crops',str(cropdir),'--mod','IR','--out',str(out)],
                             stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    peak = used
    while True:
        try:
            log, _ = child.communicate(timeout=1)
            break
        except subprocess.TimeoutExpired:
            peak = max(peak, gpu_mib()[0])
    if child.returncode:
        raise RuntimeError('classification failed: '+log[-1000:])
    return max(0, peak-used)


def stage(folder, rows, arrays):
    folder.mkdir(); combo=[]; output=[]
    for version,arr in arrays.items():
        for row in rows:
            r=dict(row); r['idx']=str(len(combo)); r['key']=version+'/'+r['key']
            output.append(r); combo.append(arr[int(row['idx'])])
    np.save(folder/'crops_IR.npy',np.stack(combo))
    with (folder/'manifest_IR.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(output)


def scores(path, keys, prefix=''):
    wanted={(prefix+k,i) for k,i in keys}; d={}
    for k, entries in load(path).items():
        for e in entries:
            ki=(k,int(e['obj']))
            if ki in wanted:
                check(ki not in d, 'duplicate output key'); d[ki]=float(e['lp_cls'][1])
    check(d.keys()==wanted,'missing score key')
    v=np.array([d[(prefix+k,i)] for k,i in keys]); check(np.isfinite(v).all(),'nonfinite log probability'); return v


def auc(v,y):
    r=rankdata(v,method='average'); h=sum(y); n=len(y)-h
    return float((sum(r[y])-h*(h+1)/2)/(h*n))


def run():
    root=Path(sys.executable).parents[2]; der=root/'data/derived'; a=root/'runs/synth_keep/aicup_synth'
    os.environ.update(HF_HOME=str(root/'cache/hf'),TORCH_HOME=str(root/'cache/torch'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    entry=root/'code_releases/hardneg-fb291de/src/spkit/classify_crops.py'
    bare=der/'crops_rect_simhe_s61'; gan=der/'crops_rect_simhe_s61gan'
    check(load(gan/'DONE_REFINE')['cfg']=='g1','wrong held-out refiner')
    m=bare/'manifest_IR.csv'; check(m.read_bytes()==(gan/m.name).read_bytes(),'held-out manifests differ')
    with m.open(encoding='utf-8-sig',newline='') as f: man=list(csv.DictReader(f))
    arrays={n:np.load(p/'crops_IR.npy',mmap_mode='r') for n,p in [('bare',bare),('gan',gan)]}
    check(arrays['bare'].shape==arrays['gan'].shape and len(man)==len(arrays['bare']),'input dimensions differ')
    stage1=load(root/'code_releases/vlmhn-5bd76ec/v3b_stage1_out.json')['train']
    difficult={(r[2],int(r[3])) for r in stage1 if r[1]=='normal' and r[5]>=0}
    split=load(der/'split_by_flight.json'); peak=0
    print(json.dumps({'entry_sha256':hashlib.sha256(entry.read_bytes()).hexdigest(),'manifest_sha256':hashlib.sha256(m.read_bytes()).hexdigest()}),flush=True)
    with tempfile.TemporaryDirectory(prefix='input_cross_',dir=a) as name:
        temp=Path(name)
        for fold in (2,3,4):
            group=f'G{fold:02d}'; rows=sorted((r for r in man if r['group']==group and int(r['obj'])%2==0 and
                  (r['label']=='hotspot' or (r['label']=='solar_panel' and (r['key'],int(r['obj'])//2) in difficult))),key=lambda r:(r['key'],int(r['obj'])))
            keys=[(r['key'],int(r['obj'])) for r in rows]; y=np.array([r['label']=='hotspot' for r in rows]); check(len(keys)==len(set(keys)) and 0<y.sum()<len(y),'bad evaluation keys')
            truth={f:load(root/'data/train/9_16_train_set/train/IR/label'/(f+'.json'))['shapes'] for f in {r['frame'] for r in rows}}
            check(all(int(split[r['frame']])==fold and truth[r['frame']][int(r['obj'])//2]['label']==r['label'] for r in rows),'wrong label/fold')
            if fold==2:
                w=a/'arm2b_2f/w_G2_s0/last.pt'
                for n in (8,32,128):
                    d=temp/f'probe{n}'; stage(d,rows[:n],arrays); peak=max(peak,official(entry,w,d,d/'out.json',peak))
                    print(json.dumps({'warmup_inputs':2*n,'observed_card_delta_mib_max':peak}),flush=True)
            d=temp/group; stage(d,rows,arrays); readings={k:[] for k in ('old/bare','old/gan','refined/bare','refined/gan')}; controls=[]
            for seed in range(3):
                tag=f'G{fold}_s{seed}'; p=d/f'out_s{seed}.json'; old=a/'arm2b_2f'; new=a/'arm2b_2fganall'
                peak=max(peak,official(entry,old/f'w_{tag}'/'last.pt',d,p,peak))
                old_ref=scores(old/f'arm2b_{tag}_s61.json',keys); old_replay=scores(p,keys,'bare/')
                rho=float(np.corrcoef(rankdata(old_ref),rankdata(old_replay))[0,1]); err=float(np.quantile(np.abs(old_ref-old_replay),.9))
                check(math.isfinite(rho) and rho>=.995 and err<=.12,f'{tag} original-input replay mismatch: rho={rho}, p90={err}')
                controls.append([round(rho,5),round(err,5)])
                for label,v in [('old/bare',old_replay),('old/gan',scores(p,keys,'gan/')),
                                ('refined/bare',scores(new/f'arm2b_{tag}_s61.json',keys)),('refined/gan',scores(new/f'arm2b_{tag}_s61gan.json',keys))]:
                    readings[label].append(auc(v,y))
            print(json.dumps({'flight':group,'hot_views':int(y.sum()),'hard_normal_views':int((~y).sum()),'replay_rho_p90':controls,
                              'mean_auc':{k:round(float(np.mean(v)),4) for k,v in readings.items()},'auc_by_seed':{k:[round(x,4) for x in v] for k,v in readings.items()}}),flush=True)


if __name__=='__main__':
    run()
