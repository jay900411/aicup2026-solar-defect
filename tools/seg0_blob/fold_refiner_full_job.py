"""#208 G04：只管理一個完整的折內 g1 產圖工作；不訓練分類器、不寫提交檔。

本機 --pack <新檔> 後以 stdin 在資料主機前景安裝（只寫全新控制目錄）。另於該目錄用 runner.py --launch。
--worker 由既有 WMI 啟動器派生；--status 唯讀；--watch 是有期限的資料主機內監看，不會重試 SSH。
"""
import argparse
import base64
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

REL='fold208-7c0986985dac'; FOLD='G04'; JOB='g04_refit_7c0986985dac'
BUNDLE='7c0986985dace30aa667dd02ef6e47e6036503ba0e2e23904f01dca978b1d253'
ACCEPT='a138e454e4a98b8fe2abc28cb14c3ce4afa12bf907999cd7e95158af26f193b9'
INPUT='68616523562fdabf6344c52cf7850d2bd4d0781232ef8bfb0bf27abdadfd052c'
B32='bbd5190bc41044a7a804d3d8697fbf5e22ec3867194afb691180f3b6d407a8ea'
WMI='452eef38a3e920de4e7ede39816f7cddad4a00a4d654c4cb3008c15769939eb8'
MIB=2**20; TERMINAL={'verified','failed','resource_stop','launch_failed'}; LIVE={'launching','starting','training','evaluating'}
PS1=r'''$ErrorActionPreference='Stop'
$Root=$PSScriptRoot
while ($Root -and -not (Test-Path -LiteralPath (Join-Path $Root 'envs\py311\python.exe'))) { $Root=Split-Path -Parent $Root }
if (-not $Root) { throw 'data root not found' }
Set-Location -LiteralPath $Root
& (Join-Path $Root 'envs\py311\python.exe') -I -B -X utf8 (Join-Path $PSScriptRoot 'runner.py') --worker
exit $LASTEXITCODE
'''.replace('\n','\r\n').encode('ascii')


def need(ok,msg):
    if not ok: raise ValueError(msg)


def sha(data): return hashlib.sha256(data).hexdigest()
def load(path): return json.loads(path.read_bytes())
def enc(x): return json.dumps(x,sort_keys=True,separators=(',',':')).encode('utf-8')


def exclusive(path,data):
    with path.open('xb') as f: f.write(data)


def atomic(path,data):
    tmp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp'); tmp.write_bytes(enc(data)); os.replace(tmp,path)


def pack(dest):
    raw=Path(__file__).read_bytes(); parts={'runner.py':raw,'start.ps1':PS1}; hashes={k:sha(v) for k,v in parts.items()}; parts['code.json']=enc(hashes)
    payload={k:base64.b64encode(v).decode('ascii') for k,v in parts.items()}
    bootstrap="""import base64,hashlib,json,pathlib,sys
r=pathlib.Path(sys.executable).parents[2]/'runs/research_20261202'/__JOB__; bb={k:base64.b64decode(v,validate=True) for k,v in __BLOBS__.items()}; expected=__HASHES__
if not set(bb)==set(expected) or not all(hashlib.sha256(v).hexdigest()==expected[k] for k,v in bb.items()): raise ValueError('transport mismatch')
r.mkdir(exist_ok=False)
for k,v in bb.items():
    with (r/k).open('xb') as f: f.write(v)
if not all((r/k).read_bytes()==v for k,v in bb.items()): raise ValueError('readback mismatch')
print('staged',r.name,expected['runner.py'])
""".replace('__JOB__',repr(JOB)).replace('__BLOBS__',repr(payload)).replace('__HASHES__',repr({k:sha(v) for k,v in parts.items()}))
    exclusive(dest,bootstrap.encode('utf-8')); print(json.dumps(hashes))


def layout(root):
    store=root/'runs/research_20261202'; a=root/'runs/synth_keep/aicup_synth'; return store/JOB,root/'code_releases'/REL,a/'gan2f_source_folds'/FOLD/'g1'


def process_mem(pid):
    need(type(pid) is int and pid>0,'invalid child PID')
    cmd=r"""$a=@((Get-Counter '\GPU Process Memory(*)\Dedicated Usage','\GPU Process Memory(*)\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples | Where-Object { $_.InstanceName -match '^pid_PID_' -and ($_.Status -eq 0 -or $_.Status -eq 1) }); $d=@($a | Where-Object { $_.Path -like '*\dedicated usage' }); $s=@($a | Where-Object { $_.Path -like '*\shared usage' }); [PSCustomObject]@{dn=$d.Count;sn=$s.Count;dedicated=[int64](($d | Measure-Object -Property CookedValue -Sum).Sum);shared=[int64](($s | Measure-Object -Property CookedValue -Sum).Sum)} | ConvertTo-Json -Compress""".replace('^pid_PID_',f'^pid_{pid}_')
    return json.loads(subprocess.check_output(['powershell','-NoProfile','-Command',cmd],text=True,timeout=30))


def free_card():
    a=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=20).strip().splitlines(); need(len(a)==1,'unexpected card count'); return int(a[0])


def preflight(root):
    job,rel,out=layout(root); store=job.parent; src=store/'paired_source_folds_G01_G02_G03_G04_v1.json'; wmi=root/'code_releases/hardneg-fb291de/wmi_start.ps1'
    need(not out.exists(),'existing full training output'); code=load(job/'code.json')
    need(set(code)=={'runner.py','start.ps1'} and all(sha((job/k).read_bytes())==v for k,v in code.items()),'control program mismatch')
    idx=rel/'bundle.json'; need(sha(idx.read_bytes())==BUNDLE,'bundle index mismatch'); file_hashes=load(idx)
    need({p.name for p in rel.iterdir()}==set(file_hashes)|{'bundle.json'} and all(sha((rel/k).read_bytes())==v for k,v in file_hashes.items()),'release contents mismatch')
    acc=store/(REL+'_source_acceptance.json'); b32=out.parents[1]/'G01/smoke_4_b32/GPU_PROBE.json'; need(sha(src.read_bytes())==INPUT and sha(acc.read_bytes())==ACCEPT and sha(b32.read_bytes())==B32,'unaccepted input/probe')
    pool=load(acc)['positive'][FOLD]; p=load(b32)
    need(pool['rows']==56652 and p['batch']==32 and p['status']=='passed','wrong fold or calibration')
    extra=math.ceil((pool['rows']-p['source_rows'])*128*80/MIB)
    minimum=4096+extra+math.ceil(p['sampled_process_dedicated_max_bytes']/MIB); free=free_card()
    need(free>=minimum and shutil.disk_usage(root).free>=3*2**30,'insufficient disk or GPU headroom')
    need(sha(wmi.read_bytes())==WMI,'unverified WMI launcher')
    ps=r'''@(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object { $_.CommandLine -and $_.CommandLine -match '(gan_refine_fold|gan_refine_2f|gan_refine_cond)\.py' }).Count'''
    n=int(subprocess.check_output(['powershell','-NoProfile','-Command',ps],timeout=45,text=True).strip()); need(n==0,'another refiner is active')
    return {'free_mib':free,'min_mib':minimum,'free_disk_bytes':shutil.disk_usage(root).free,'runner_sha256':code['runner.py']},pool,src,wmi


def log_progress(out):
    p=out/'train.log'
    if not p.is_file(): return 0,False
    with p.open('rb') as f:
        f.seek(max(0,p.stat().st_size-65536)); text=f.read().decode('utf-8','replace')
    nums=re.findall(r'(?m)^\d\d:\d\d:\d\d it (\d+) D ',text)
    return int(nums[-1]) if nums else 0, bool(re.search(r'(?m)^\d\d:\d\d:\d\d train done ',text))


def inputs(out,expected):
    r=load(out/'source_intake.json'); b=load(out/'first_source_batch.json')
    need(all(r[k]==expected[k] for k in ('held_flight','rows','source_tensor_sha256','train_idx_sha256','eval_original_idx_sha256','receipt_sha256')),'actual first input mismatch')
    need(b['n']==32 and re.fullmatch(r'[a-f0-9]{64}',b['drawn_original_indices_sha256']),'first batch mismatch'); return b


def outputs(root,out,src,expected):
    import numpy as np
    import torch
    need((out/'DONE').read_text(encoding='utf-8')=='ok' and log_progress(out)==(30000,True),'missing final training evidence'); inputs(out,expected)
    m=load(out/'metrics.json'); cfg=m['cfg']
    for k,v in {'cfg':'g1','fold':FOLD,'train':True,'audit_source':False,'smoke':0,'ngf':64,'nb':9,'lam_nce':1.,'lam_low':5.,'lr':.0002,'seed':0,'iters':30000,'bs':32}.items(): need(cfg[k]==v,'wrong final config '+k)
    need(Path(cfg['receipt']).resolve()==src.resolve() and m['n_eval']==4000 and m['black_unchanged'] is True,'bad eval/config receipt')
    for k in ('kid_before','kid_after'):
        need(len(m[k])==2 and all(math.isfinite(float(v)) for v in m[k]),'incomplete KID')
    for k in ('auc_real_vs_before','auc_real_vs_after'): need(0<=m[k]<=1,'bad evaluator AUC')
    for k in ('hot_contrast_ratio_median','neg_contrast_ratio_median','hot_peak_shift_px_median','mean_abs_change','secs'): need(math.isfinite(float(m[k])),'missing metric '+k)
    with np.load(out/'samples.npz',allow_pickle=False) as f:
        need(set(f.files)=={'real','before','after','kind'} and Counter(f['kind'].tolist())==Counter(hot=12,neg=6,realtrain=6),'sample membership mismatch')
        for k in ('real','before','after'): need(f[k].shape==(24,128,80) and f[k].dtype==np.uint8,'bad sample image array')
        before=f['before']; after=f['after']; mask=before<=8; need(np.array_equal(before[mask],after[mask]),'sample black guard failed')
    weight=out/'G_ema.pt'; new=torch.load(weight,map_location='cpu',weights_only=True)
    old=torch.load(root/'runs/synth_keep/aicup_synth/gan2f/g1/G_ema.pt',map_location='cpu',weights_only=True) # 驗收程序只比形狀，不參與訓練。
    need(new.keys()==old.keys() and all(v.shape==old[k].shape and v.dtype==old[k].dtype and bool(torch.isfinite(v).all()) for k,v in new.items()),'weight schema/nonfinite')
    need(any(not torch.equal(v,old[k]) for k,v in new.items()),'weights identical to full-pool g1')
    return {k:sha((out/k).read_bytes()) for k in ('G_ema.pt','metrics.json','samples.npz','source_intake.json','first_source_batch.json','DONE')}


def state_values(status, **kw):
    need(status in LIVE|TERMINAL,'unknown job state'); return dict(status=status,updated=time.time(),**kw)


def launch(root):
    job,_,_=layout(root); check,_,_,wmi=preflight(root); need(not (job/'state.json').exists(),'existing state; refusing duplicate launch')
    exclusive(job/'launch.claim',enc(check)); atomic(job/'state.json',state_values('launching',preflight=check))
    try:
        r=subprocess.run(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(wmi),'-Script',str(job/'start.ps1'),'-Log',str(job/'wmi.log')],capture_output=True,timeout=60)
        line=r.stdout.decode('utf-8','replace').strip(); x=re.fullmatch(r'wmi create 0 pid ([1-9]\d*)',line)
        need(r.returncode==0 and x is not None,'WMI creation not confirmed')
        exclusive(job/'wmi_receipt.json',enc({'wmi_wrapper_pid':int(x.group(1)),'at':time.time()})); print('WMI accepted; polling for actual first step',flush=True)
    except Exception:
        if load(job/'state.json')['status']=='launching': atomic(job/'state.json',state_values('launch_failed',reason='launch_not_confirmed'))
        raise
    deadline=time.monotonic()+100
    while time.monotonic()<deadline:
        r=load(job/'state.json')
        if r['status'] in TERMINAL|{'training','evaluating'}: print(json.dumps(r),flush=True); return
        time.sleep(2)
    print(json.dumps(load(job/'state.json')),flush=True)  # 未確認首步就只報目前狀態。


def worker(root):
    job,rel,out=layout(root); p=None; status='failed'; reason='setup_error'; extra={}; t0=time.monotonic(); ticks=0; last_step=0; last_change=t0; first_shared=None
    exclusive(job/'worker.claim',enc({'supervisor_pid':os.getpid(),'at':time.time()}))
    def publish(s,**fields):
        r=state_values(s,supervisor_pid=os.getpid(),child_pid=(p.pid if p else None),**extra,**fields); atomic(job/'state.json',r)
        with (job/'observations.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(r)+'\n')
    try:
        check,expected,src,_=preflight(root); need(load(job/'launch.claim')['runner_sha256']==check['runner_sha256'],'launcher/worker disagreement'); publish('starting',preflight=check)
        env=os.environ|{'HF_HOME':str(root/'cache/hf'),'TORCH_HOME':str(root/'cache/torch'),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1','TMP':str(root/'cache/tmp'),'TEMP':str(root/'cache/tmp'),'PYTHONIOENCODING':'utf-8'}
        cmd=[sys.executable,'-I','-B','-X','utf8',str(rel/'gan_refine_fold.py'),'--cfg','g1','--train','--fold',FOLD,'--receipt',str(src),'--bs','32','--iters','30000']
        with (job/'child.log').open('xb') as f:
            p=subprocess.Popen(cmd,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT); publish('starting')
            while True:
                try: rc=p.wait(timeout=15 if ticks==0 else 30); break
                except subprocess.TimeoutExpired: pass
                elapsed=time.monotonic()-t0; gpu=process_mem(p.pid); free=free_card(); ticks+=1
                if p.poll() is not None: rc=p.returncode; break
                step,eval_stage=log_progress(out); phase='evaluating' if eval_stage else ('training' if step else 'starting')
                if step:
                    inputs(out,expected)
                    if step!=last_step: last_change=time.monotonic(); last_step=step
                if gpu['dn'] and gpu['sn'] and gpu['dedicated']>0:
                    if first_shared is None: first_shared=gpu['shared']
                    extra['max_sampled_dedicated_bytes']=max(extra.get('max_sampled_dedicated_bytes',0),gpu['dedicated']); extra['max_sampled_shared_bytes']=max(extra.get('max_sampled_shared_bytes',0),gpu['shared'])
                    if gpu['shared']>512*MIB or gpu['shared']-first_shared>256*MIB or free<1024:
                        status='resource_stop'; reason='live_gpu_guard'; extra['guard_reading']={'gpu':gpu,'card_free_mib':free}; raise RuntimeError(reason)
                elif step or elapsed>180: reason='missing_child_gpu_counters'; raise RuntimeError(reason)
                if step==0 and elapsed>300: reason='first_step_timeout'; raise RuntimeError(reason)
                publish(phase,step=step,card_free_mib=free,process_gpu=gpu,no_progress_warning=(phase=='training' and time.monotonic()-last_change>900))
        reason='child_exit_'+str(rc); need(rc==0,reason); reason='artifact_validation'; h=outputs(root,out,src,expected)
        exclusive(job/'result.json',enc({'bundle_sha256':BUNDLE,'output_hashes':h,'full_steps':30000,'fold':FOLD,'child_rc':rc})); status='verified'; reason='artifacts_verified'
    except Exception as e:
        extra['error_type']=type(e).__name__; raise
    finally:
        if p is not None and p.poll() is None:
            # 此 Popen 持有我們親自啟動之子程序的 Windows handle，不按名稱搜尋、不終止任何其他帳號的程序。
            p.terminate(); p.wait(timeout=30)
        publish(status,reason=reason,step=log_progress(out)[0])


def watch(job):
    # 單一遠端程式、有期限。安靜時每 5 分鐘讀一次；不把 SSH 失敗當可重試事件。
    previous=None
    for i in range(6):
        s=load(job/'state.json'); state=s['status']; age=time.time()-s['updated']
        if state not in LIVE|TERMINAL or state in TERMINAL or s.get('no_progress_warning') or age>360:
            print(json.dumps({'event':'terminal_or_attention','state':s,'age_s':round(age)}),flush=True); return
        if state=='evaluating' and previous!=state: print(json.dumps({'event':'quality_evaluation','step':s.get('step')}),flush=True)
        previous=state
        if i!=5: time.sleep(300)
    print(json.dumps({'event':'watch_window_end','status':state,'step':s.get('step')}),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); m=ap.add_mutually_exclusive_group(required=True)
    m.add_argument('--pack',type=Path); m.add_argument('--launch',action='store_true'); m.add_argument('--worker',action='store_true'); m.add_argument('--status',action='store_true'); m.add_argument('--watch',action='store_true'); a=ap.parse_args()
    if a.pack: pack(a.pack)
    else:
        R=Path(sys.executable).parents[2]; j=layout(R)[0]
        if a.launch: launch(R)
        elif a.worker: worker(R)
        elif a.watch: watch(j)
        else: print(json.dumps(load(j/'state.json')),flush=True)
