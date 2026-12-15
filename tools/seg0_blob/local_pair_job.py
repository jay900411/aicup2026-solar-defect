"""局部成對產圖的單工作入口；只做產圖器試跑／訓練，不含分類器。--pack 在本機綁定可讀的獨立版本。"""
import argparse,base64,hashlib,json,math,os,pathlib,re,shutil,subprocess,sys,time
from pathlib import Path

R=Path(sys.executable).parents[2]; area=R/'runs/research_20261202/local_pair_R1b'; ROOT=Path(__file__).resolve().parent
WMI='452eef38a3e920de4e7ede39816f7cddad4a00a4d654c4cb3008c15769939eb8'
PS=r'''$ErrorActionPreference='Stop'
$Root=$PSScriptRoot
while ($Root -and -not (Test-Path -LiteralPath (Join-Path $Root 'envs\py311\python.exe'))) { $Root=Split-Path -Parent $Root }
if (-not $Root) { throw 'project root not found' }
Set-Location -LiteralPath $Root
& (Join-Path $Root 'envs\py311\python.exe') -I -B -X utf8 (Join-Path $PSScriptRoot 'local_pair_job.py') --worker
exit $LASTEXITCODE
'''.replace('\n','\r\n').encode('ascii')

def sha(b):return hashlib.sha256(b).hexdigest()
def need(x,msg):
    if not x: raise ValueError(msg)
def read(p):return json.loads(p.read_bytes())
def write_new(p,x):
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,sort_keys=True)
def state(s,**kw):
    p=area/('state.'+str(os.getpid())+'.tmp'); p.write_text(json.dumps(dict(status=s,updated=time.time(),**kw)),encoding='utf-8'); os.replace(p,area/'state.json')

def pack(out):
    files={n:(ROOT/n).read_bytes() for n in ('local_pair_job.py','local_pair_renderer.py','fold_refiner_source.py','paired_source_split.py','fold_refiner_gpu_probe.py')}; files['start.ps1']=PS
    h={k:sha(v) for k,v in files.items()}; raw=json.dumps(h,sort_keys=True,separators=(',',':')).encode(); bundle=sha(raw); files['bundle.json']=raw
    s='''import base64,hashlib,json,pathlib,sys
r=pathlib.Path(sys.executable).parents[2]/'code_releases'/'localpair-__PREFIX__'; fs={k:base64.b64decode(v,validate=True) for k,v in __INPUT__.items()}; hashes=__HASHES__
if set(fs)!=set(hashes) or any(hashlib.sha256(fs[k]).hexdigest()!=h for k,h in hashes.items()): raise ValueError('bad transport')
if r.exists():
    if {p.name for p in r.iterdir()}!=set(fs) or any((r/k).read_bytes()!=v for k,v in fs.items()): raise ValueError('existing release differs')
else:
    r.mkdir(exist_ok=False)
    for k,v in fs.items():
        with (r/k).open('xb') as f: f.write(v)
if any((r/k).read_bytes()!=v for k,v in fs.items()): raise ValueError('staging verification failed')
print('staged',r.name,hashes['bundle.json'])
'''.replace('__PREFIX__',bundle[:12]).replace('__INPUT__',repr({k:base64.b64encode(v).decode() for k,v in files.items()})).replace('__HASHES__',repr(h|{'bundle.json':bundle}))
    with out.open('x',encoding='utf-8') as f:f.write(s)
    print('localpair-'+bundle[:12],bundle)

def code():
    raw=(ROOT/'bundle.json').read_bytes(); h=json.loads(raw); need(ROOT.name=='localpair-'+sha(raw)[:12] and {p.name for p in ROOT.iterdir()}==set(h)|{'bundle.json'} and all(sha((ROOT/k).read_bytes())==v for k,v in h.items()),'wrong release'); return sha(raw)

def env():return os.environ|{'HF_HOME':str(R/'cache/hf'),'TORCH_HOME':str(R/'cache/torch'),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1','TEMP':str(R/'cache/tmp'),'TMP':str(R/'cache/tmp'),'PYTHONIOENCODING':'utf-8'}

def available():
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip().splitlines(); need(len(gpu)==1 and shutil.disk_usage(R).free>=3*2**30,'storage/card guard')
    ps=r'''@(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object { $_.CommandLine -and $_.CommandLine -match '(gan_refine_fold|gan_refine_cond|local_pair_renderer)\.py' }).Count'''
    n=int(subprocess.check_output(['powershell','-NoProfile','-Command',ps],text=True,timeout=35).strip()); need(n==0,'another generator active'); return int(gpu[0])

def cmd(mode,b):return [sys.executable,'-I','-B','-X','utf8',str(ROOT/'local_pair_renderer.py'),mode,'--batch',str(b)]

def probes():
    code(); need(available()>=4096,'small batch headroom')
    for b in (1,8):
        d=area/f'probe_b{b}'
        if not d.exists():
            subprocess.run(cmd('--probe',b),env=env(),check=True)
        q=read(d/'checked.json'); need(q['pass'] and q['batch']==b and min(q['weight_change_first'])>0 and q['steps']==4,'invalid probe'); print(json.dumps(q),flush=True)

def checks():
    digest=code(); p=read(area/'probe_b8/checked.json'); need(p['pass'] and p['batch']==8 and p['steps']==4,'batch 8 not verified'); need(available()>=max(5000,2048+math.ceil(p['dedicated_sampled_max']/2**20)),'not enough free memory')
    need(not (area/'candidate').exists(),'candidate output exists'); w=R/'code_releases/hardneg-fb291de/wmi_start.ps1'; need(sha(w.read_bytes())==WMI,'wrong WMI helper'); return w,digest

def launch():
    w,release=checks(); write_new(area/'launch.claim',{'release':release,'at':time.time()}); state('launching',release=release)
    try:
        p=subprocess.run(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(w),'-Script',str(ROOT/'start.ps1'),'-Log',str(area/'wmi.log')],capture_output=True,timeout=60); m=re.fullmatch(r'wmi create 0 pid ([1-9]\d*)',p.stdout.decode('utf-8','replace').strip()); need(p.returncode==0 and m,'WMI start not confirmed'); write_new(area/'wmi.json',{'pid':int(m.group(1))})
    except Exception:
        if read(area/'state.json')['status']=='launching':state('launch_unconfirmed')
        raise
    until=time.monotonic()+100
    while time.monotonic()<until:
        q=read(area/'state.json');
        if q['status'] in ('training','verified','failed'): print(json.dumps(q)); return
        time.sleep(2)
    print(json.dumps(read(area/'state.json')))

def progress():
    p=area/'train.log'; lines=p.read_text(encoding='utf-8',errors='replace').splitlines() if p.exists() else []
    for l in reversed(lines):
        if not l.startswith('{'):continue
        try:q=json.loads(l)
        except ValueError:continue
        if 'step' in q:return q
    return {}

def worker():
    p=None; result='failed'; why='preflight'; kw={}
    try:
        _,rel=checks(); need(read(area/'launch.claim')['release']==rel,'wrong control release'); write_new(area/'worker.claim',{'pid':os.getpid()}); state('starting'); d=area/'candidate'
        with (area/'train.log').open('xb') as f:
            p=subprocess.Popen(cmd('--train',8),env=env(),cwd=R,stdout=f,stderr=subprocess.STDOUT); start=time.monotonic(); why='training'
            while True:
                try:rc=p.wait(timeout=10); break
                except subprocess.TimeoutExpired:pass
                z=progress()
                if (d/'first_step.json').is_file() and z:
                    fr=read(d/'first_step.json'); need(fr['batch']==8 and min(fr['weight_change'])>0,'first step invalid'); state('training',child=p.pid,step=z['step'],seconds=z['seconds'])
                elif time.monotonic()-start>240:raise RuntimeError('no verified first step')
        why='child_exit_'+str(rc); need(rc==0,'training failed'); why='validate'; m=read(d/'metrics.json'); h=read(d/'DONE.json'); need(set(h)=={'renderer_ema.pt','review.npz','inputs.json','first_step.json','metrics.json','condition_map.json','style_bank.npz'} and all(sha((d/k).read_bytes())==v for k,v in h.items()),'output digest mismatch')
        import numpy as np
        with np.load(d/'review.npz',allow_pickle=False) as z:
            a,b=z['before'],z['after']; need(a.shape==b.shape==(8,128,80) and a.dtype==b.dtype==np.uint8 and np.array_equal(a[a<=8],b[a<=8]) and m['preview_pixel_sha256']==[sha(t.tobytes()) for t in b],'bad preview payload')
        need(m['steps']==4096 and m['batch']==8 and m['holdout_real_n']==512 and all(math.isfinite(m[t]) for t in ('holdout_corrupt_mae_gray','holdout_restored_mae_gray','condition_difference_gray')),'metrics incomplete'); result='verified'; why='generator_only'; kw={'steps':4096,'output_hashes':h}
    finally:
        if p is not None and p.poll() is None: p.terminate(); p.wait(timeout=30) # 僅自己 Popen 的子程序 handle
        state(result,reason=why,**kw)

def watch():
    for i in range(6):
        q=read(area/'state.json'); age=time.time()-q['updated']
        if q['status'] not in ('launching','starting','training') or age>300:print(json.dumps({'event':'terminal_or_attention','state':q,'age':round(age)}),flush=True);return
        if i!=5:time.sleep(300)
    print(json.dumps({'event':'watch_window_end','state':q}),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); g=ap.add_mutually_exclusive_group(required=True); g.add_argument('--pack',type=Path); g.add_argument('--probe',action='store_true'); g.add_argument('--launch',action='store_true'); g.add_argument('--worker',action='store_true'); g.add_argument('--watch',action='store_true'); g.add_argument('--status',action='store_true'); a=ap.parse_args()
    if a.pack: pack(a.pack)
    elif a.probe:probes()
    elif a.launch:launch()
    elif a.worker:worker()
    elif a.watch:watch()
    else:print(json.dumps(read(area/'state.json')))
