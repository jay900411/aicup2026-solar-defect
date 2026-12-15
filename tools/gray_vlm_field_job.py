"""在獲准的 Windows RTX 5090 工作區明確啟動一次場測：CPU 檢查 → 全量訓練 → 獨立重載 → 盲判 → 組檔。不登入、不上傳。

SP_ROOT 指向正式資料根目錄。執行：python -I -B -u tools/gray_vlm_field_job.py --run --base <v39a的submission.json> [--name aicup_solar_gray_examples_vN]
"""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import gpu_pressure_attribution as pressure
import gray_label_study as shared
import gray_vlm_field as field
sys.path.pop(0)
c=field.c
NAME='aicup_solar_gray_examples_v1'
START, FLOOR, BUILD = 24427, 2048, 4096  # 同模型、同批次的實測資源線；組檔只跑小分類器。不是效果判準。
HOURS=6
WAIT_MINUTES=90  # 階段之間等共用卡回到開跑條件的上限；不終止別人的程序。


def commands(base):
    py=[sys.executable,'-I','-B','-u','-X','utf8']; fit=py+[str(HERE/'gray_vlm_fullfit.py')]; apply=py+[str(HERE/'gray_vlm_field.py')]
    return {'check-inputs':fit+['check-inputs'], **{s:fit+[s,'--run',NAME] for s in ('fit','replay')},
            **{s:apply+[s,'--run',NAME,'--base',str(base)] for s in ('score','build')}}


def stop_own(p,root):
    if p.poll() is not None: return
    c.need(isinstance(p,subprocess.Popen) and p.pid!=os.getpid() and Path(p.args[0]).resolve()==Path(sys.executable).resolve(),'不是本工作啟動的 Python')
    if os.name=='nt':  # 真正的部署平台：除了自己持有的 Windows 程序控制代碼，再核父程序、執行檔、工作目錄與完整參數。
        import psutil
        try:
            child=psutil.Process(p.pid); me=psutil.Process()
            c.need(child.ppid()==me.pid and child.pid not in {v.pid for v in me.parents()} and
                   Path(child.exe()).samefile(sys.executable) and Path(child.cwd()).samefile(root) and
                   child.cmdline()[1:]==p.args[1:], '子程序身分不符，不終止')
            cpu=child.cpu_times();print('[stop own worker]',child.pid,'cpu_seconds',cpu.user+cpu.system,flush=True)
        except psutil.NoSuchProcess:
            if p.poll() is not None: return
            raise
    p.terminate();p.wait(timeout=25)  # 不掃描、比對名稱或終止其他作業。


def guard(p,root,free_mib,timeout,interval=5.):
    """唯一的中止條件是 nvidia-smi 整卡剩餘量跌破保留量、子程序失敗或本工作時限。逐程序觀察只做歸因。"""
    end=time.monotonic()+timeout
    try:
        while p.poll() is None:
            if free_mib()<FLOOR: raise RuntimeError(f'顯存低於 {FLOOR} MiB，僅停止自己的程序')
            left=end-time.monotonic()
            if left<=0: raise RuntimeError('本次前景工作已到時限')
            try: p.wait(timeout=min(interval,left))
            except subprocess.TimeoutExpired: pass
        if p.returncode!=0: raise RuntimeError(f'子程序 exit={p.returncode}')
    finally:
        if p.poll() is None: stop_own(p,root)


def room(root,need_mib,gpu=None,trainers=None):
    """回傳 (可開跑, 說明)。磁碟不足是硬錯；其他人正在用卡就等。"""
    c.need(shutil.disk_usage(root).free>2**30,'資料碟剩餘不足 1 GiB')
    busy=(trainers or shared.trainers)(); free,util=(gpu or shared.gpu)()
    ok=busy==0 and free>=need_mib and (need_mib<START or util<=20)
    return ok,f'free_mib={free} util={util} project_trainers={busy} need_mib={need_mib}'


def wait_for_room(root,need_mib,deadline,settle=3.,poll=60.,sleep=time.sleep,gpu=None,trainers=None):
    """先讓前一階段釋放顯存（原控制程式也停 3 秒），再在時限內等共用卡回到條件。"""
    sleep(settle); cap=min(deadline,time.monotonic()+WAIT_MINUTES*60)
    while True:
        ok,info=room(root,need_mib,gpu,trainers)
        if ok: return info
        if time.monotonic()+poll>cap: raise RuntimeError('共用卡在等待上限內沒有回到開跑條件：'+info)
        print('[wait gpu]',info,flush=True); sleep(poll)


class Observer:
    """獨立執行緒取同期逐程序顯存，只供歸因；讀不到就記「無法歸因」，不拿來中止訓練。"""
    def __init__(self,root):
        self.root=root;self.stop=threading.Event();self.ready=threading.Event();self.error=None;self.last=0.;self.low=None;self.terminal=None
        self.counter_errors=0
        self.thread=threading.Thread(target=self.collect,daemon=True,name=NAME+'-memory-observer')

    def ok(self): return self.thread.is_alive() and self.error is None and time.monotonic()-self.last<=30

    def collect(self):
        ring=deque(maxlen=25);dev=ctr=None;last_own=None;saved=False
        try:
            import psutil
            owner=(os.getpid(),psutil.Process().create_time());dev=pressure.Device();ctr=pressure.Counters()
            c.need('RTX 5090' in dev.name,'此次保留量只在 RTX 5090 實測過')
            while True:
                s=pressure.snapshot(dev,ctr,owner);ring.append(s)
                if s['p'] is None:self.counter_errors+=1  # 單次計數失敗：該樣本無法歸因，觀察繼續。
                self.last=time.monotonic()
                if any(v['this_job'] for v in (s['p'] or {}).values()):last_own=self.last
                if s['free_mib']<FLOOR and self.low is None:self.low=s['free_mib']
                self.ready.set()
                if last_own is not None and self.last-last_own<=45 and not saved and (s['free_mib']<FLOOR or self.stop.is_set() and self.terminal!='DONE exit=0 stage=full'):
                    evidence=pressure.evidence(ring,FLOOR,self.terminal);folder=self.root/'logs/gpu_pressure'/NAME
                    folder.mkdir(parents=True,exist_ok=True);field.full.write_new(folder/('incident-'+time.strftime('%Y%m%d-%H%M%S')+'.json'),evidence);saved=True
                if self.stop.is_set():break
                self.stop.wait(5)
        except Exception as exc:
            self.error=type(exc).__name__+': '+str(exc)
        finally:
            self.ready.set()
            if ctr is not None:ctr.close()
            if dev is not None:dev.close()

    def begin(self):
        self.thread.start(); self.ready.wait(30)
        print('[observation]','per-process attribution active' if self.ok() else 'unavailable, continuing without attribution: '+str(self.error),flush=True)

    def close(self,terminal):
        self.terminal=terminal;self.stop.set()
        if self.thread.ident is not None:self.thread.join(timeout=20)


def delivered(root):
    d=c.local(root,'runs/research_20261203/gray_vlm_field/'+NAME+'/delivery')
    rec=json.loads(c.local(d,'delivery.json').read_bytes());h=c.file_sha(c.local(d,'submission.json'))
    c.need(rec['submission_sha256']==h and rec['base_sha256']==field.BASE and rec['checker_sha256']==field.CHECKER and
           rec['image_list_sha256']==field.LIST and rec['added']+rec['removed']>0,'未核實新檔、差集或官方檢查')
    return {k:rec[k] for k in ('submission_sha256','scored','added','removed','retained_hot')}


def main():
    global NAME
    ap=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);ap.add_argument('--base',type=Path,required=True)
    ap.add_argument('--run',action='store_true',required=True);ap.add_argument('--name',default=NAME);a=ap.parse_args()
    c.need(re.fullmatch(r'aicup_solar_gray_examples_v[1-9][0-9]?',a.name),'不是本場測的具名輸出');NAME=a.name
    c.need(os.name=='nt' and os.environ.get('SP_ROOT'),'需在獲准執行此競賽的正式 Windows GPU 工作區明確設定 SP_ROOT')
    root=Path(os.environ['SP_ROOT']).resolve();base=a.base.resolve(strict=True); stages=commands(base)
    field.baseline(root,base);train=c.run_path(root,NAME);field_dir=c.local(root,'runs/research_20261203/gray_vlm_field/'+NAME)
    job=c.local(root,'runs/research_20261203/gray_vlm_field_jobs/'+NAME)
    c.need(not any(p.exists() for p in (job,train,field_dir)),'輸出位置已存在，不覆寫或補跑')
    plan=dict(study=NAME,out=job.relative_to(root).as_posix(),start_free_mib=START,running_free_mib=FLOOR,build_free_mib=BUILD,
              stages=list(stages),base_sha256=field.BASE,max_hours=HOURS,wait_minutes=WAIT_MINUTES,source_sha256={s:c.file_sha(c.local(field.REPO,s)) for s in
              (*field.SRC,'tools/gray_vlm_field_job.py','tools/gpu_pressure_attribution.py','tools/gray_label_study.py')})
    shared.check_start(root,plan); job.mkdir(parents=True,exist_ok=False);field.full.write_new(job/'plan.json',plan)
    env=os.environ|{'SP_ROOT':str(root),'TEMP':str(root/'cache/tmp'),'TMP':str(root/'cache/tmp'),'HF_HUB_OFFLINE':'1',
                    'TRANSFORMERS_OFFLINE':'1','PYTHONUTF8':'1','HF_HUB_DISABLE_TELEMETRY':'1'}
    end=time.monotonic()+HOURS*3600; obs=Observer(root); stage='check-inputs';terminal='DONE exit=1 stage=preflight'
    try:
        for stage,cmd in stages.items():
            print('[stage]',stage,time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
            with (job/(stage+'.log')).open('xb') as log:
                if stage=='check-inputs':
                    subprocess.run(cmd,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=max(1,end-time.monotonic()));continue
                if stage=='fit':obs.begin()
                print('[room]',wait_for_room(root,BUILD if stage=='build' else START,end),flush=True)
                p=subprocess.Popen(cmd,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                print('[worker]',stage,'pid',p.pid,flush=True)
                guard(p,root,lambda:shared.gpu()[0],end-time.monotonic())
            if stage=='fit': field.full.read_fit(train)
            if stage=='replay': field.checkpoint(train)
        receipt=delivered(root);field.full.write_new(job/'verified.json',receipt)
        terminal='DONE exit=0 stage=full';print('[verified candidate]',json.dumps(receipt),flush=True)
    finally:
        if terminal!='DONE exit=0 stage=full':terminal='DONE exit=1 stage='+stage
        obs.close(terminal)
        with (job/'DONE').open('x',encoding='ascii') as f:f.write(terminal+'\n')
        print('[observation]',obs.error or 'ok','counter_errors',obs.counter_errors,flush=True)


if __name__=='__main__':main()
