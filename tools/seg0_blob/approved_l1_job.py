"""在資料碟上以既有 WMI 入口串行跑正式分類器；不碰提交或其他工作。"""
import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from approved_l1_classifier import AREA,ROOT,TRAINER,WMI_SHA,SUBSET_SHA,hashfile,enc,read,need,excl
NAMES=('approved_l1_classifier.py','approved_l1_run.py','approved_l1_job.py')
START=b"$ErrorActionPreference='Stop'\r\n$root=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)\r\nSet-Location -LiteralPath $root\r\n& (Join-Path $root 'envs\\py311\\python.exe') -I -B -X utf8 (Join-Path $PSScriptRoot 'approved_l1_job.py') --worker\r\nexit $LASTEXITCODE\r\n"
ORDER=[(arm,s) for s in (0,1,2) for arm in ('approved','source')]

def pack(path):
    files={n:(HERE/n).read_bytes() for n in NAMES};files['run_solar_classifier.ps1']=START;files['protocol.md']=(HERE.parents[1]/'docs/spec/approved-l1-classifier.md').read_bytes();files['bundle.json']=enc({n:hashlib.sha256(b).hexdigest() for n,b in files.items()});tag='solar-hotspot-'+hashlib.sha256(files['bundle.json']).hexdigest()[:12];data={n:base64.b64encode(b).decode('ascii') for n,b in files.items()}
    loader="""import pathlib,hashlib,base64,sys,json
loc=pathlib.Path(sys.executable).parents[2]/'code_releases'/TAG; data={n:base64.b64decode(t,validate=True) for n,t in PAYLOAD.items()}; idx=json.loads(data['bundle.json']); h=lambda b:hashlib.sha256(b).hexdigest()
if loc.name!='solar-hotspot-'+h(data['bundle.json'])[:12] or any(h(data[n])!=v for n,v in idx.items()):raise ValueError('bad bundle')
if loc.exists():
 if set(p.name for p in loc.iterdir())!=set(data) or any((loc/n).read_bytes()!=b for n,b in data.items()):raise ValueError('different existing release')
else:
 loc.mkdir()
 for n,b in data.items():
  with (loc/n).open('xb') as f:f.write(b)
if any((loc/n).read_bytes()!=b for n,b in data.items()):raise ValueError('incomplete deployment')
state=loc.parents[1]/'runs/research_20261202/solar_hotspot_L1_224_v1/prepared.json';print('verified',loc.name,'prepared',h(state.read_bytes()))
""".replace('TAG',repr(tag)).replace('PAYLOAD',repr(data));
    with path.open('x',encoding='utf-8') as f:f.write(loader)
    print(tag)

def bundle():
    p=HERE/'bundle.json';b=read(p); need(HERE.name=='solar-hotspot-'+hashfile(p)[:12] and set(b)==set(NAMES)|{'protocol.md','run_solar_classifier.ps1'} and {x.name for x in HERE.iterdir()}==set(b)|{'bundle.json'} and all(hashfile(HERE/n)==h for n,h in b.items()),'release differs');need(read(AREA/'prepared.json')['approval_sha256']==SUBSET_SHA,'not released');return hashfile(p)

def childcmd(arm,seed,b,probe):return [sys.executable,'-I','-B','-X','utf8',str(HERE/'approved_l1_run.py'),'--arm',arm,'--seed',str(seed),'--bs',str(b)]+(['--probe'] if probe else [])
def env():return os.environ|{'HF_HOME':str(ROOT/'cache/hf'),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TORCH_HOME':str(ROOT/'cache/torch'),'HF_HUB_DISABLE_TELEMETRY':'1','TEMP':str(ROOT/'cache/tmp'),'TMP':str(ROOT/'cache/tmp'),'PYTHONIOENCODING':'utf-8'}
def verify(d,arm,seed,b,probe):
    v=read(d/'observed.json');need(v['verified'] and v['probe']==probe and v['batch']==b and v['seed']==seed and v['arm']==arm and v['prepared_sha']==hashfile(AREA/'prepared.json') and v['runner_sha']==hashfile(HERE/'approved_l1_run.py') and hashfile(d/'last_logits.npy')==v['logits_sha'],'bad final run or scores');first=read(d/'first.json');need(first['head_change']>0 and first['init_sha']==v['init_model'] and v['shared_max']<=512*2**20,'no parameter update or memory overflow')
    if not probe:need(v['epochs']==12 and v['steps']==12*(v['fit']//128) and v['weights_sha']==hashfile(d/'last.pt'),'wrong final model');
    return v

def probes():
    bundle()
    for b in (8,32,64,128):
        d=AREA/f'probe_b{b}'
        if not d.exists():subprocess.run(childcmd('approved',0,b,True),env=env(),check=True)
        v=verify(d,'approved',0,b,True);print('probe',b,'dedicated',v['dedicated_max'],'shared',v['shared_max'],'steps',v['steps'],flush=True)

def state(status,**kw):
    p=AREA/('state_'+str(os.getpid())+'.tmp');p.write_bytes(enc({'status':status,'updated':time.time(),**kw}));os.replace(p,AREA/'state.json')

def preflight():
    h=bundle();need(shutil.disk_usage(ROOT).free>2*2**30 and hashfile(TRAINER/'wmi_start.ps1')==WMI_SHA,'disk or launcher mismatch');verify(AREA/'probe_b128','approved',0,128,True);return h

def launch():
    h=preflight();need(not (AREA/'state.json').exists() and not any((AREA/f'{a}_s{s}').exists() for a,s in ORDER),'trial already started');excl(AREA/'launch.json',{'release':h,'prepared':hashfile(AREA/'prepared.json')});state('launching')
    q=subprocess.run(['powershell','-NoProfile','-File',str(TRAINER/'wmi_start.ps1'),'-Script',str(HERE/'run_solar_classifier.ps1'),'-Log',str(AREA/'worker.log')],capture_output=True,timeout=60);m=re.fullmatch(r'wmi create 0 pid ([1-9]\d*)',q.stdout.decode(errors='replace').strip());need(q.returncode==0 and m,'WMI launch not confirmed; inspect before any relaunch');excl(AREA/'launched.json',{'pid':int(m.group(1))})
    until=time.monotonic()+150
    while time.monotonic()<until:
        v=read(AREA/'state.json')
        if v['status'] in ('training','trained','failed'):break
        time.sleep(2)
    print(json.dumps(read(AREA/'state.json')));need(read(AREA/'state.json')['status']!='failed','worker failed')

def epoch_of(log):
    if not log.exists():return 0
    ep=re.findall(r'^\[ep (\d+)/12\]',log.read_text(encoding='utf-8',errors='replace'),re.M);return int(ep[-1]) if ep else 0

def worker():
    arm=None;seed=None;child=None
    try:
        h=preflight();need(read(AREA/'launch.json')=={'release':h,'prepared':hashfile(AREA/'prepared.json')},'launch inputs changed');excl(AREA/'worker.json',{'pid':os.getpid()}); results={};arms={}
        for arm,seed in ORDER:
            d=AREA/f'{arm}_s{seed}';log=AREA/(d.name+'.log');state('starting',arm=arm,seed=seed);t=time.monotonic();last=t;prior=-1
            with log.open('xb') as f:
                child=subprocess.Popen(childcmd(arm,seed,128,False),env=env(),cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
                while True:
                    try:rc=child.wait(timeout=12);break
                    except subprocess.TimeoutExpired:pass
                    if (d/'first.json').exists():
                        fr=read(d/'first.json');need(fr['head_change']>0 and fr['arm']==arm and fr['seed']==seed,'wrong first update');ep=epoch_of(log)
                        if ep!=prior:last=time.monotonic();prior=ep
                        state('training',arm=arm,seed=seed,child=child.pid,epochs_logged=ep,first_update=True,stale=time.monotonic()-last>900,finished=list(results))
                    else:need(time.monotonic()-t<360,'no verified training batch')
            need(rc==0,'trainer exit '+str(rc));v=verify(d,arm,seed,128,False);results[d.name]=hashfile(d/'observed.json');arms[arm,seed]=v;child=None
            if arm=='source':
                u=arms['approved',seed];need(all(u[k]==v[k] for k in ('prepared_sha','init_model','draws_sha','eval_order_sha','pair_counts','steps','fit','eval')),'unmatched arms in seed '+str(seed))
        excl(AREA/'trained.json',{'receipts':results,'prepared':hashfile(AREA/'prepared.json'),'release':h});state('trained',finished=list(results))
    except BaseException as e:
        if child is not None and child.poll() is None:child.terminate();child.wait(timeout=30)
        state('failed',arm=arm,seed=seed,error=type(e).__name__+': '+str(e));raise

def watch():
    initial=read(AREA/'state.json');old=(initial.get('arm'),initial.get('seed'))
    for i in range(6):
        v=read(AREA/'state.json');key=(v.get('arm'),v.get('seed'))
        if v['status'] not in ('launching','starting','training') or v.get('stale') or time.time()-v['updated']>400:print(json.dumps(v),flush=True);return
        if key!=old:print(json.dumps({'new_run':key,'finished':v.get('finished',[])}),flush=True);old=key
        if i<5:time.sleep(300)
    print(json.dumps({'watch_window_ended':True,'state':v}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--pack',type=Path)
    for name in ('probes','launch','worker','watch'):g.add_argument('--'+name,action='store_true')
    a=p.parse_args()
    if a.pack:pack(a.pack)
    else:{'probes':probes,'launch':launch,'worker':worker,'watch':watch}[next(k for k in ('probes','launch','worker','watch') if getattr(a,k))]()
