"""Windows 共享 GPU 的唯讀事件採樣。只在指定研究仍執行時觀察；不變更驅動設定或操作其他程序。"""
import argparse
import ctypes as C
from collections import deque
from datetime import datetime
import json
import ntpath
import os
from pathlib import Path
import re
import sys
import time
import uuid

MIB=2**20
INSTANCE=re.compile(r'^pid_(\d+)_luid_0x([\da-f]+)_0x([\da-f]+)_phys_(\d+)(?:#\d+)?$',re.I)

def target_bytes(rows,luid):
    by_pid={}; phys=set()
    for name,value in rows:
        m=INSTANCE.fullmatch(name)
        if not m or (int(m[2],16),int(m[3],16))!=luid: continue
        pid=int(m[1]);phys.add(int(m[4]))
        if value is None or value<0: raise ValueError('unavailable target counter')
        if value==0: continue  # WDDM 可留下同 PID 的零值別名；不相加、不遮蔽唯一非零值
        if pid in by_pid: raise ValueError('multiple nonzero counters for target PID')
        by_pid[pid]=value
    if len(phys)!=1: raise ValueError('missing or ambiguous target adapter')
    return by_pid


def increases(old,new):
    if not old or old['p'] is None or new['p'] is None:return None
    result=[]
    for pid,p in new['p'].items():
        prev=old['p'].get(pid); born=p['born']
        if born is None:continue
        if prev and prev['born']==born and prev['exe']==p['exe']:
            base=prev['bytes'];label='same process'
        elif born>old['epoch']:
            base=0;label='new process'
        else:continue  # 先前未列／身分無法確認，不把缺值當零
        if p['bytes']>base:result.append({'pid':int(pid),'exe':p['exe'],'this_job':p.get('this_job',False),'before_bytes':base,'bytes':p['bytes'],'delta_bytes':p['bytes']-base,'comparison':label})
    return sorted(result,key=lambda x:-x['delta_bytes'])


def evidence(history, floor, terminal=None):
    """只保留接近事件的證據。名單分為可比較增量和僅在場，不記完整程序清冊。"""
    seq=list(history); last=seq[-1]
    near=[s for s in seq if 0<=last['epoch']-s['epoch']<=45]
    event=min(near,key=lambda s:s['free_mib'])
    before=max((s for s in seq if s['epoch']<event['epoch'] and s['p'] is not None),key=lambda s:s['free_mib'],default=None)
    def summary(s):
        return None if s is None else {k:s[k] for k in ('at','total_mib','free_mib','counter_error') if k in s}
    def entry(pid,p):
        return {'pid':int(pid),'exe':p['exe'],'dedicated_bytes':p['bytes'],'this_job':p.get('this_job',False)}
    ranked=sorted((event['p'] or {}).items(),key=lambda v:-v[1]['bytes'])
    growth=increases(before,event); first=[] if before is None else [entry(i,p) for i,p in ranked if i not in before['p']]
    return {'terminal':terminal,'guard_mib':floor,'sampled_below_guard':event['free_mib']<floor,
            'baseline':summary(before),'event_sample':summary(event),'latest_sample':summary(last),
            'increases':growth[:5] if growth is not None else None,'first_seen_on_gpu':first[:5],
            'present_by_size':[entry(i,p) for i,p in ranked[:5]],
            'note':'Windows per-process dedicated usage, not an exact decomposition of card memory. Presence, process name or an unobserved threshold does not establish who caused a stop.'}


class Device:
    """NVML 唯讀整卡量測；DXGI 只列介面卡，用名稱與廠商唯一配對其 LUID。"""
    def __init__(self):
        self.dll=C.WinDLL(str(Path(os.environ['SystemRoot'])/'System32/nvml.dll'));d=self.dll
        if d.nvmlInit_v2()!=0:raise RuntimeError('NVML init failed')
        n=C.c_uint();h=C.c_void_p();buf=C.create_string_buffer(128)
        if d.nvmlDeviceGetCount_v2(C.byref(n))!=0 or n.value!=1 or d.nvmlDeviceGetHandleByIndex_v2(0,C.byref(h))!=0 or d.nvmlDeviceGetName(h,buf,len(buf))!=0:raise RuntimeError('unique NVIDIA adapter required')
        self.handle=h;self.name=buf.value.decode('utf-8');self.luid=self.dxgi_luid()
    def dxgi_luid(self):
        class Luid(C.Structure):_fields_=[('lo',C.c_uint32),('hi',C.c_int32)]
        class Desc(C.Structure):_fields_=[('name',C.c_wchar*128),('vendor',C.c_uint32),('device',C.c_uint32),('subsys',C.c_uint32),('revision',C.c_uint32),('ded',C.c_size_t),('system',C.c_size_t),('shared',C.c_size_t),('luid',Luid),('flags',C.c_uint32)]
        def com(ptr,i,ret,types,*args):
            vt=C.cast(ptr,C.POINTER(C.POINTER(C.c_void_p))).contents
            return C.WINFUNCTYPE(ret,C.c_void_p,*types)(vt[i])(ptr,*args)
        dx=C.WinDLL(str(Path(os.environ['SystemRoot'])/'System32/dxgi.dll'));fac=C.c_void_p();iid=C.create_string_buffer(uuid.UUID('770aae78-f26f-4dba-a829-253c83d1b387').bytes_le)
        if dx.CreateDXGIFactory1(C.byref(iid),C.byref(fac))!=0:raise RuntimeError('DXGI enumeration unavailable')
        hits=[]
        try:
            for i in range(32):
                adapter=C.c_void_p();rc=com(fac,12,C.c_int32,(C.c_uint32,C.POINTER(C.c_void_p)),i,C.byref(adapter))
                if (rc & 0xffffffff)==0x887a0002:break  # DXGI_ERROR_NOT_FOUND
                if rc!=0:raise RuntimeError('DXGI adapter enumeration failed')
                try:
                    desc=Desc()
                    if com(adapter,10,C.c_int32,(C.POINTER(Desc),),C.byref(desc))!=0:raise RuntimeError('DXGI description unavailable')
                    if desc.vendor==0x10de and not desc.flags&2 and desc.name.strip().casefold()==self.name.strip().casefold():hits.append((desc.luid.hi&0xffffffff,desc.luid.lo))
                finally:com(adapter,2,C.c_uint32,())
        finally:com(fac,2,C.c_uint32,())
        if len(hits)!=1:raise RuntimeError('cannot uniquely match NVIDIA device to Windows LUID')
        return hits[0]
    def memory(self):
        class Mem(C.Structure):_fields_=[('total',C.c_uint64),('free',C.c_uint64),('used',C.c_uint64)]
        m=Mem()
        if self.dll.nvmlDeviceGetMemoryInfo(self.handle,C.byref(m))!=0:raise RuntimeError('NVML free memory unavailable')
        return m.total,m.free
    def close(self):self.dll.nvmlShutdown()


class Counters:
    def __init__(self):
        self.dll=C.WinDLL(str(Path(os.environ['SystemRoot'])/'System32/pdh.dll'));self.q=C.c_void_p();self.c=C.c_void_p();d=self.dll
        if d.PdhOpenQueryW(None,0,C.byref(self.q))!=0:raise RuntimeError('PDH query unavailable')
        if d.PdhAddEnglishCounterW(self.q,C.c_wchar_p(r'\GPU Process Memory(*)\Dedicated Usage'),0,C.byref(self.c))!=0:
            self.close();raise RuntimeError('GPU Process Memory / Dedicated Usage unavailable')
    def rows(self):
        class U(C.Union):_fields_=[('large',C.c_int64),('fp',C.c_double),('ptr',C.c_void_p)]
        class V(C.Structure):_fields_=[('status',C.c_uint32),('v',U)]
        class Item(C.Structure):_fields_=[('name',C.c_wchar_p),('value',V)]
        d=self.dll
        if d.PdhCollectQueryData(self.q)!=0:raise RuntimeError('PDH collection unavailable')
        for _ in range(2):
            size=C.c_uint32();num=C.c_uint32();fn=d.PdhGetFormattedCounterArrayW
            rc=fn(self.c,0x400,C.byref(size),C.byref(num),None)&0xffffffff
            if rc!=0x800007d2 or not 0<size.value<=32*1024*1024:raise RuntimeError(f'PDH sizing failed: {rc:#x}')
            buf=C.create_string_buffer(size.value);rc=fn(self.c,0x400,C.byref(size),C.byref(num),buf)&0xffffffff
            if rc==0x800007d2:continue
            if rc!=0 or num.value*C.sizeof(Item)>len(buf):raise RuntimeError(f'PDH read failed: {rc:#x}')
            items=C.cast(buf,C.POINTER(Item));return [(items[i].name,items[i].value.v.large if items[i].value.status in (0,1) else None) for i in range(num.value)]
        raise RuntimeError('PDH instance list unstable')
    def close(self):self.dll.PdhCloseQuery(self.q)


def verified_owner(pid,root):
    """由已知本工作控制端提供自己的 PID，不以其他程序的命令列反推歸屬。"""
    import psutil
    p=psutil.Process(pid)
    if pid==os.getpid() or os.path.normcase(p.exe())!=os.path.normcase(sys.executable) or os.path.normcase(p.cwd())!=os.path.normcase(str(root)):
        raise ValueError('需本工作已核對的控制 Python PID 與專案目錄')
    return p.pid,p.create_time()


def snapshot(dev,counters,owner):
    import psutil
    stamp=time.time();total,free=dev.memory();data={'epoch':stamp,'at':datetime.fromtimestamp(stamp).astimezone().isoformat(timespec='seconds'),'total_mib':total//MIB,'free_mib':free//MIB,'p':None}
    try: vals=target_bytes(counters.rows(),dev.luid)
    except (ValueError,RuntimeError) as e:data['counter_error']=str(e);return data
    procs={};owner_alive=False
    if owner is not None:
        try:owner_alive=psutil.Process(owner[0]).create_time()==owner[1]
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    for pid,b in vals.items():
        name='unknown';born=None;own=False
        try:
            obj=psutil.Process(pid);name=ntpath.basename(obj.name());born=obj.create_time()
            if owner_alive:own=(pid,born)==owner or (obj.ppid()==owner[0] and born>=owner[1])  # 只比控制 PID 與建立時間，不讀任何程序的命令列或帳號
            if not obj.is_running():name='unknown';born=None;own=False
        except (psutil.NoSuchProcess,psutil.AccessDenied,psutil.ZombieProcess):pass
        procs[str(pid)]={'exe':name,'born':born,'bytes':b,'this_job':own}
    data['p']=procs;return data


def main():
    ap=argparse.ArgumentParser();act=ap.add_mutually_exclusive_group(required=True);act.add_argument('--probe',action='store_true');act.add_argument('--watch',action='store_true');ap.add_argument('--study',required=True,help='runs 下此研究的目錄（僅此作業期間取樣）');ap.add_argument('--minutes',type=int,default=45);ap.add_argument('--job-pid',type=int,help='該工作啟動時取得的控制程序 PID；持續觀察時必填');a=ap.parse_args()
    root=Path(os.environ.get('SP_ROOT') or Path(sys.executable).parents[2]).resolve();study=(root/a.study).resolve()
    if (root/'runs').resolve() not in study.parents or not study.is_dir():raise SystemExit('需要 runs 下的已登記研究目錄')
    recovery=(study/'recovery-plan.json').is_file();plan_path=study/('original-plan.json' if recovery else 'plan.json')
    p=json.loads(plan_path.read_bytes());selected=json.loads((study/'recovery-plan.json').read_bytes()) if recovery else p
    if (root/selected['out']).resolve()!=study:raise SystemExit('研究與登記輸出不符')
    floor=p['running_free_mib'];success=selected['success_marker'] if recovery else 'DONE exit=0 stage=full'
    if type(floor) is not int or floor<=0 or not 1<=a.minutes<=720:raise SystemExit('需有效顯存保留量與有限觀察時段（1～720 分鐘）')
    marker=study/'DONE'
    if a.watch and marker.is_file():print('JOB_ALREADY_ENDED no watch');return
    if a.watch and not a.job_pid:ap.error('--watch 需要本工作控制程序的 --job-pid')
    owner=verified_owner(a.job_pid,root) if a.job_pid else None
    ring=deque(maxlen=25);dev=Device();ctr=None
    try:
        ctr=Counters()
        if a.probe:
            s=snapshot(dev,ctr,owner);v=s['p']
            if v is None:raise RuntimeError(s['counter_error'])
            own=[{'pid':int(pid),'exe':p['exe'],'dedicated_mib':round(p['bytes']/MIB)} for pid,p in v.items() if p['this_job']]
            print(json.dumps({'adapter':dev.name,'mapped_by':'unique NVIDIA DXGI name and LUID','free_mib':s['free_mib'],'nonzero_gpu_pids':len(v),'pids_with_name_and_birth':sum(p['exe']!='unknown' and p['born'] is not None for p in v.values()),'this_job':own}));return
        t0=time.monotonic();last_note=t0;healthy=3;last_own=None
        while time.monotonic()-t0<a.minutes*60:
            s=snapshot(dev,ctr,owner)
            end=marker.read_text(encoding='ascii',errors='replace').strip() if marker.is_file() else None
            if end==success:print('JOB_COMPLETE watcher stopped',flush=True);return
            now=time.monotonic()
            if s['p'] and any(p['this_job'] for p in s['p'].values()):last_own=now
            if last_own is None:
                if end or now-t0>=120:print('NO_VERIFIED_PROJECT_GPU_PROCESS no attribution',flush=True);return
                time.sleep(5);continue
            if now-last_own>120:print('PROJECT_GPU_PROCESS_GONE watcher stopped',flush=True);return
            ring.append(s);low=s['free_mib']<floor
            if end or (low and healthy>=3):
                terminal=end if end and re.fullmatch(r'DONE exit=-?\d+ stage=[\w-]{1,80}',end) else ('unrecognized' if end else None)
                entry=evidence(ring,floor,terminal);entry['reason']='job_nonzero_or_unrecognized' if end else 'live_low_memory';entry['adapter']=dev.name
                # 資源證據不入訓練／原失敗結果目錄。只留事件前後增量與少數同刻在場程序，不落整段程序清單。
                folder=root/'logs/gpu_pressure'/re.sub(r'[^a-zA-Z0-9_.-]','_',study.name);folder.mkdir(parents=True,exist_ok=True)
                report=folder/('incident-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f')+'.json')
                with report.open('x',encoding='utf-8') as f:json.dump(entry,f,ensure_ascii=False)
                print('PRESSURE_EVIDENCE',report.relative_to(root).as_posix(),'threshold_seen',entry['sampled_below_guard'],flush=True)
            if end:return
            healthy=0 if low else min(3,healthy+1)
            if time.monotonic()-last_note>=600:print('WATCH_ACTIVE',s['at'],'per_process_available',s['p'] is not None,flush=True);last_note=time.monotonic()
            time.sleep(5)
        print('WATCH_WINDOW_END',flush=True)
    finally:
        if ctr is not None:ctr.close()
        dev.close()

if __name__=='__main__':main()
