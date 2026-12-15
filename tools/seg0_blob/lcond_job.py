"""只管理條件式生成器及其判別器；兩臂串行、不訓練下游分類器。先 --freeze，再 --probe，再 --launch。"""
import argparse,base64,hashlib,json,math,os,re,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(sys.executable).parents[2];HERE=Path(__file__).resolve().parent; A=ROOT/'runs/research_20261202/labelled_gan_L1'
WMI='452eef38a3e920de4e7ede39816f7cddad4a00a4d654c4cb3008c15769939eb8'; SOURCES=('lcond_job.py','lcond_train.py','lcond_models.py','lcond_inputs.py','lcond_labels.py','local_pair_renderer.py','fold_refiner_source.py','paired_source_split.py','fold_refiner_gpu_probe.py')
PS=r'''$ErrorActionPreference='Stop'
$Root=$PSScriptRoot
while ($Root -and -not (Test-Path -LiteralPath (Join-Path $Root 'envs\py311\python.exe'))) { $Root=Split-Path -Parent $Root }
if (-not $Root) { throw 'data root not found' }
Set-Location -LiteralPath $Root
& (Join-Path $Root 'envs\py311\python.exe') -I -B -X utf8 (Join-Path $PSScriptRoot 'lcond_job.py') --worker
exit $LASTEXITCODE
'''.replace('\n','\r\n').encode('ascii')
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_bytes())
def enc(x):return json.dumps(x,sort_keys=True,separators=(',',':')).encode()
def need(x,msg):
    if not x:raise ValueError(msg)
def excl(p,b):
    with p.open('xb') as f:f.write(b)
def state(s,**kw):
    p=A/('state.'+str(os.getpid())+'.tmp');p.write_bytes(enc({'status':s,'updated':time.time(),**kw}));os.replace(p,A/'state.json')
def pack(dst):
    files={n:(HERE/n).read_bytes() for n in SOURCES};files['start.ps1']=PS; raw=enc({k:sha(v) for k,v in files.items()});h=sha(raw);files['bundle.json']=raw
    s="""import pathlib,json,hashlib,base64,sys
r=pathlib.Path(sys.executable).parents[2]/'code_releases'/'lcond-__TAG__';dd={k:base64.b64decode(v,validate=True) for k,v in __DATA__.items()}; hh=__HASHES__
assert set(dd)==set(hh) and all(hashlib.sha256(b).hexdigest()==hh[k] for k,b in dd.items())
if r.exists():
    if {p.name for p in r.iterdir()}!=set(dd) or any((r/k).read_bytes()!=b for k,b in dd.items()):raise ValueError('existing release differs')
else:
    r.mkdir()
    for k,b in dd.items():
        with (r/k).open('xb') as f:f.write(b)
assert all((r/k).read_bytes()==b for k,b in dd.items());print('staged',r.name,hh['bundle.json'])
""".replace('__TAG__',h[:12]).replace('__DATA__',repr({k:base64.b64encode(v).decode() for k,v in files.items()})).replace('__HASHES__',repr({k:sha(v) for k,v in files.items()}));excl(dst,s.encode());print('lcond-'+h[:12],h)
def bundle():
    p=HERE/'bundle.json';h=read(p); need(HERE.name=='lcond-'+sha(p.read_bytes())[:12] and set(h)==set(SOURCES)|{'start.ps1'} and {f.name for f in HERE.iterdir()}==set(h)|{'bundle.json'} and all(sha((HERE/k).read_bytes())==v for k,v in h.items()),'invalid release');return sha(p.read_bytes())
def env():return os.environ|{'HF_HOME':str(ROOT/'cache/hf'),'TORCH_HOME':str(ROOT/'cache/torch'),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1','TMP':str(ROOT/'cache/tmp'),'TEMP':str(ROOT/'cache/tmp'),'PYTHONIOENCODING':'utf-8'}
def cmd(*args):return [sys.executable,'-I','-B','-X','utf8',str(HERE/'lcond_train.py'),*args]
def room():
    s=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip().splitlines();need(len(s)==1 and shutil.disk_usage(ROOT).free>=3*2**30,'GPU/disk capacity not verified')
    ps=r'''@(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object { $_.CommandLine -and $_.CommandLine -match '(gan_refine_fold|gan_refine_cond|local_pair_renderer|lcond_train)\.py' }).Count''';need(int(subprocess.check_output(['powershell','-NoProfile','-Command',ps],text=True,timeout=30).strip())==0,'another renderer active');return int(s[0])
def probes():
    bundle(); need(room()>=4096,'not enough free memory');freeze=read(A/'frozen.json');need(freeze['status']=='fixed_before_training','labels not frozen')
    for b in (1,8):
        d=A/f'probe_b{b}'
        if not d.exists():subprocess.run(cmd('--probe','--batch',str(b)),env=env(),check=True)
        v=read(d/'PASS.json');need(v['status']=='passed' and v['steps']==4 and v['batch']==b and v['label_ledger']==freeze['ledger_sha256'],'invalid probe');print(json.dumps({k:v[k] for k in ('batch','G_params','D_params','allocated_peak','dedicated_max','shared_max','semantic_gradient','status')}),flush=True)
def checks():
    bh=bundle();p=read(A/'probe_b8/PASS.json');f=read(A/'frozen.json');need(p['status']=='passed' and p['label_ledger']==f['ledger_sha256'] and f['requests_sha256']==sha((A/'generation_requests.jsonl').read_bytes()),'preflight mismatch');need(room()>=max(5120,2048+math.ceil(p['dedicated_max']/2**20)),'not enough headroom');w=ROOT/'code_releases/hardneg-fb291de/wmi_start.ps1';need(sha(w.read_bytes())==WMI,'unverified WMI helper');return bh,w
def launch():
    h,w=checks();need(not (A/'state.json').exists() and not (A/'feedback').exists() and not (A/'control').exists(),'would overwrite prior attempt');excl(A/'launch.claim',enc({'bundle':h,'frozen_sha256':sha((A/'frozen.json').read_bytes())}));state('launching')
    try:
        q=subprocess.run(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(w),'-Script',str(HERE/'start.ps1'),'-Log',str(A/'wmi.log')],capture_output=True,timeout=60);m=re.fullmatch(r'wmi create 0 pid ([1-9]\d*)',q.stdout.decode('utf-8','replace').strip());need(q.returncode==0 and m,'unconfirmed WMI create');excl(A/'wmi.json',enc({'pid':int(m.group(1))}))
    except Exception:
        if read(A/'state.json')['status']=='launching':state('launch_unconfirmed')
        raise
    until=time.monotonic()+120
    while time.monotonic()<until:
        s=read(A/'state.json');
        if s['status'] in ('training','verified','failed'):print(json.dumps(s),flush=True);return
        time.sleep(2)
    print(json.dumps(read(A/'state.json')),flush=True)
def progress(log):
    if not log.exists():return {}
    for line in reversed(log.read_text(encoding='utf-8',errors='replace').splitlines()):
        if line.startswith('{'):
            try:q=json.loads(line)
            except ValueError:continue
            if 'step' in q:return q
    return {}
def checkarm(d,plan):
    import numpy as np
    h=read(d/'DONE.json');need(set(h)=={'generator.pt','judges.pt','styles.npz','run_inputs.json','first.json','semantic_gradient.json','metrics.json','critic_dev.json','image_labels.jsonl','images.npy'} and all(sha((d/k).read_bytes())==v for k,v in h.items()),'bad terminal artifacts'); met=read(d/'metrics.json');need(met['steps']==4096 and met['batch']==8 and met['arm']==d.name,'wrong run'); ar=np.load(d/'images.npy',mmap_mode='r',allow_pickle=False); records=[json.loads(l) for l in (d/'image_labels.jsonl').read_bytes().splitlines()];need(len(ar)==len(plan)==len(records)==met['pair_count'],'wrong pair count');need(ar.shape==(len(plan),128,80) and ar.dtype==np.uint8,'wrong image array')
    for i,(x,y) in enumerate(zip(records,plan,strict=True)):
        need(all(x[k]==v for k,v in y.items()) and x['image_file']=='images.npy' and x['image_index']==i and x['image_sha256']==sha(ar[i].tobytes()) and not x['human_approved'] and not x['downstream_released'],'wrong frozen label or image id')
    return met,h
def worker():
    p=None;status='failed';why='preflight';extra={}
    try:
        h,_=checks();claim=read(A/'launch.claim');need(claim=={'bundle':h,'frozen_sha256':sha((A/'frozen.json').read_bytes())},'input changed after launch');excl(A/'worker.claim',enc({'pid':os.getpid()}));plan=[json.loads(l) for l in (A/'generation_requests.jsonl').read_bytes().splitlines()];results={};mets={}
        for arm in ('control','feedback'):
            checks();d=A/arm;need(not d.exists(),'arm already exists');log=A/(arm+'.log');why=arm+'_child_error';state('starting',arm=arm);begin=last=time.monotonic();step=0
            with log.open('xb') as lf:
                p=subprocess.Popen(cmd('--train','--arm',arm,'--batch','8'),env=env(),cwd=ROOT,stdout=lf,stderr=subprocess.STDOUT)
                while True:
                    try:rc=p.wait(timeout=15);break
                    except subprocess.TimeoutExpired:pass
                    z=progress(log)
                    if (d/'first.json').exists() and z:
                        fr=read(d/'first.json');need(min(fr['weight_delta'])>0,'missing parameter update');new=z['step'];last=time.monotonic() if new!=step else last;step=new;state('training',arm=arm,step=step,child=p.pid,elapsed=z.get('seconds'),no_progress_warning=time.monotonic()-last>600)
                    elif time.monotonic()-begin>300:raise RuntimeError('no verified first batch')
            need(rc==0,'nonzero child exit');why=arm+'_verify';mets[arm],results[arm]=checkarm(d,plan);p=None
        u,v=mets['control'],mets['feedback'];need(all(u[k]==v[k] for k in ('initial','schedule_sha256','train_ids','generation_requests','label_ledger','seen')),'arms not matched');need(u['semantic_gradient']['applied_weight']==0 and v['semantic_gradient']['applied_weight']>0,'wrong ablation');excl(A/'result.json',enc({'arms':results,'steps_per_arm':4096,'pairs_per_arm':v['pair_count'],'same_schedule':True,'label_ledger_sha256':v['label_ledger'],'requests_sha256':v['generation_requests'],'approved':False}));status='verified';why='generator_and_critic_only';extra={'steps_per_arm':4096,'pair_count_per_arm':v['pair_count']}
    finally:
        if p is not None and p.poll() is None:p.terminate();p.wait(timeout=30)
        state(status,reason=why,**extra)
def watch():
    last=None
    for i in range(6):
        s=read(A/'state.json');age=time.time()-s['updated']
        if s['status'] not in ('launching','starting','training') or s.get('no_progress_warning') or age>360:print(json.dumps({'event':'terminal_or_attention','state':s,'age':round(age)}),flush=True);return
        if last and s.get('arm') and last!=s['arm']:print(json.dumps({'event':'arm_change','state':s}),flush=True)
        if s.get('arm'):last=s['arm']
        if i<5:time.sleep(300)
    print(json.dumps({'event':'watch_window_end','state':s}),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);m=ap.add_mutually_exclusive_group(required=True);m.add_argument('--pack',type=Path);m.add_argument('--freeze',action='store_true');m.add_argument('--probe',action='store_true');m.add_argument('--launch',action='store_true');m.add_argument('--worker',action='store_true');m.add_argument('--watch',action='store_true');m.add_argument('--status',action='store_true');q=ap.parse_args()
    if q.pack:pack(q.pack)
    elif q.freeze:bundle();subprocess.run(cmd('--freeze'),env=env(),check=True)
    elif q.probe:probes()
    elif q.launch:launch()
    elif q.worker:worker()
    elif q.watch:watch()
    else:print(json.dumps(read(A/'state.json')))
