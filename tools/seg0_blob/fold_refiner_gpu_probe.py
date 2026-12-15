"""四步真實訓練探針：直接執行已驗收的折內入口，只旁觀參數，於寫權重／做品質評估前離開。

在資料主機專案解譯器用 python -I -B 執行。預設 G01 每步一對圖；若放大，只允許已有相鄰較小批次通過的收據。
不修改封存套件，不產生可提交的模型。Windows 顯存取樣不是連續峰值，另報 torch allocator 的精確高水位。
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time


RELEASE='fold208-7c0986985dac'
BUNDLE_SHA='7c0986985dace30aa667dd02ef6e47e6036503ba0e2e23904f01dca978b1d253'
ACCEPT_SHA='a138e454e4a98b8fe2abc28cb14c3ce4afa12bf907999cd7e95158af26f193b9'
NAMES=('generator_in','generator_out','discriminator','projection')
MIB=1024**2


def need(ok,msg):
    if not ok: raise ValueError(msg)


def read(p): return json.loads(p.read_bytes())
def sha(x): return hashlib.sha256(x).hexdigest()


def card():
    a=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=15).strip().splitlines()
    need(len(a)==1,'expected one selected card'); return dict(zip(('used_mib','free_mib','total_mib','util_percent'),map(int,a[0].split(',')),strict=True))


def process_memory():
    ps=r"""$a=@((Get-Counter '\GPU Process Memory(*)\Dedicated Usage','\GPU Process Memory(*)\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples | Where-Object { $_.InstanceName -match '^pid_PID_' -and ($_.Status -eq 0 -or $_.Status -eq 1) }); $d=@($a | Where-Object { $_.Path -like '*\dedicated usage' }); $s=@($a | Where-Object { $_.Path -like '*\shared usage' }); [PSCustomObject]@{dedicated_n=$d.Count;shared_n=$s.Count;dedicated_bytes=[int64](($d | Measure-Object -Property CookedValue -Sum).Sum);shared_bytes=[int64](($s | Measure-Object -Property CookedValue -Sum).Sum)} | ConvertTo-Json -Compress""".replace('^pid_PID_',f'^pid_{os.getpid()}_')
    r=json.loads(subprocess.check_output(['powershell','-NoProfile','-Command',ps],text=True,timeout=30).strip())
    need(r['dedicated_n']>0 and r['shared_n']>0 and r['dedicated_bytes']>0 and r['shared_bytes']>=0,'missing process GPU counters')
    return r


def lines_of(text):
    lines=[x.strip() for x in text.splitlines()]
    marks=('iters = a.smoke if a.smoke else a.iters','bi, xs_u8 = draw_source(S, a.bs)','if it % 200 == 0 or it == 1:',"torch.save(G_ema.state_dict(), OUT / 'G_ema.pt')")
    need(all(lines.count(x)==1 for x in marks),'unrecognised training boundaries')
    return dict(zip((lines.index(x)+1 for x in marks),('init','begin','after','stop'),strict=True))


def verify_steps(rows):
    need(len(rows)==4,'incomplete four-step probe')
    for i,(r,lr) in enumerate(zip(rows,(.0002,.0002,.0001,0.),strict=True),1):
        need(r['step']==i and math.isclose(r['lr'],lr,rel_tol=0,abs_tol=1e-12),'incorrect learning-rate schedule')
        need(all(math.isfinite(r[k]) for k in ('loss_g','loss_d','seconds')) and r['seconds']>0,'invalid loss/timing')
        need(r['ema_equal'] and set(r['parameters'])==set(NAMES),'missing parameter or EMA mismatch')
        for k,p in r['parameters'].items():
            need(math.isfinite(p['delta_max']) and (p['changed']>0 and p['delta_max']>0 if lr else p['changed']==0 and p['delta_max']==0),f'{k}: wrong update at step {i}')


def run(batch):
    import numpy as np
    root=Path(sys.executable).parents[2]; store=root/'runs/research_20261202'; rel=root/'code_releases'/RELEASE
    receipt=store/'paired_source_folds_G01_G02_G03_G04_v1.json'; acceptance=store/(RELEASE+'_source_acceptance.json')
    need(sha(acceptance.read_bytes())==ACCEPT_SHA,'wrong CPU acceptance'); approved=read(acceptance)
    index=rel/'bundle.json'; need(sha(index.read_bytes())==BUNDLE_SHA==approved['bundle_sha256'],'unverified bundle')
    files=read(index); need({p.name for p in rel.iterdir()}==set(files)|{'bundle.json'},'unexpected release contents')
    for name,digest in files.items(): need(sha((rel/name).read_bytes())==digest,'release member mismatch: '+name)
    need(sha(receipt.read_bytes())==approved['input_receipt_sha256'],'wrong source document'); expected=approved['positive']['G01']
    entry=rel/'gan_refine_fold.py'; sites=lines_of(entry.read_text(encoding='utf-8')); train=root/'runs/synth_keep/aicup_synth/gan2f_source_folds/G01'
    out=train/f'smoke_4_b{batch}'; need(not out.exists(),'probe output exists; do not reuse it')
    start_card=card(); reserve=4096; larger_than=None
    if batch>1:
        prev=train/f'smoke_4_b{batch//2}'/'GPU_PROBE.json'; p=read(prev)
        need(p['status']=='passed' and p['batch']==batch//2 and p['bundle_sha256']==BUNDLE_SHA and p['flight']=='G01','smaller probe not verified')
        verify_steps(p['steps']); reserve=max(reserve,2048+2*math.ceil(p['sampled_process_dedicated_max_bytes']/MIB)); larger_than=sha(prev.read_bytes())
    disk=shutil.disk_usage(root).free; need(disk>=2*1024**3 and start_card['free_mib']>=reserve,'insufficient preflight headroom')
    os.environ.update(HF_HOME=str(root/'cache/hf'),TORCH_HOME=str(root/'cache/torch'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TEMP=str(root/'cache/tmp'),TMP=str(root/'cache/tmp'))
    import torch
    torch.cuda.init(); torch.cuda.reset_peak_memory_stats(); steps=[]; samples=[]; prev_w={}; info={}; last_time=None; stopped=False

    def sample(phase):
        m=process_memory(); v=card(); samples.append({'phase':phase,**m,'card_free_mib':v['free_mib']})
        need(m['shared_bytes']<=512*MIB and m['shared_bytes']-samples[0]['shared_bytes']<=256*MIB and v['free_mib']>=1024,'resource stop; do not increase batch')

    def snapshot(g):
        # SpectralNorm 的有效 weight 會因 buffer 更新而變，故觀測 Adam 真正持有的 weight_orig。
        tensors=(g['G'].e0[1].weight,g['G'].dec[-1].weight,g['D'].d1[0].weight_orig,g['H'][0].m[0].weight)
        need(all(x.requires_grad and x.is_cuda for x in tensors),'not CUDA trainable parameters')
        return {k:t.detach().cpu().numpy().copy() for k,t in zip(NAMES,tensors,strict=True)}

    class ProbeEnd(Exception): pass

    def on_line(frame,event,arg):
        nonlocal prev_w,last_time,stopped
        if event!='line' or frame.f_lineno not in sites: return on_line
        what=sites[frame.f_lineno]; g=frame.f_globals
        if what=='init':
            need(g['S'].is_cuda and g['RT'].is_cuda and g['RH'].is_cuda,'input not on CUDA')
            got=read(out/'source_intake.json')
            for k in ('source_tensor_sha256','train_idx_sha256','eval_original_idx_sha256','rows','receipt_sha256'):
                need(got[k]==expected[k],'CUDA intake differs from CPU receipt: '+k)
            rr=g['rr']; hold=g['hold']; stem=lambda r:Path(r['key']).stem
            t={int(r['idx']) for r in rr if stem(r) not in hold}; h={int(r['idx']) for r in rr if stem(r) in hold}
            need(t and h and t.isdisjoint(h) and len(t)+len(h)==len(rr) and t==set(g['idx_tr'].tolist()) and h==set(g['idx_ho'].tolist()) and len(g['RT'])==len(t) and len(g['RH'])==len(h),'target split mismatch')
            info.update(source_rows=got['rows'],source_tensor_sha256=got['source_tensor_sha256'],target_train_rows=len(t),target_hold_rows=len(h))
            torch.cuda.synchronize(); prev_w=snapshot(g); info['setup_peak_alloc_bytes']=torch.cuda.max_memory_allocated(); info['setup_peak_reserved_bytes']=torch.cuda.max_memory_reserved()
            sample('initialised'); torch.cuda.reset_peak_memory_stats()
        elif what=='begin':
            need(last_time is None,'nested iteration'); torch.cuda.synchronize(); last_time=time.perf_counter()
        elif what=='after':
            torch.cuda.synchronize(); elapsed=time.perf_counter()-last_time; last_time=None
            it=g['it']; need(tuple(g['xs_u8'].shape)==(batch,128,80)==tuple(g['xr_u8'].shape),'actual model-input batch shape differs')
            curr=snapshot(g); diffs={k:np.abs(curr[k]-prev_w[k]) for k in curr}; prev_w=curr
            params={k:{'changed':int(np.count_nonzero(v)),'delta_max':float(np.max(v))} for k,v in diffs.items()}
            eq=torch.equal(g['G_ema'].dec[-1].weight,g['G'].dec[-1].weight) and torch.equal(g['G_ema'].e0[1].weight,g['G'].e0[1].weight)
            steps.append({'step':it,'lr':g['lr'],'loss_g':float(g['gl'].detach()),'loss_d':float(g['dl'].detach()),'seconds':elapsed,'ema_equal':eq,'parameters':params})
            sample('after_'+str(it))
        elif what=='stop':
            verify_steps(steps); g['LOG'].flush(); g['LOG'].close(); stopped=True; raise ProbeEnd
        return on_line

    entryfile=str(entry)
    def trace(frame,event,arg):
        return on_line if event=='call' and frame.f_code.co_name=='<module>' and frame.f_code.co_filename==entryfile else None

    argv,oldtrace=sys.argv[:],sys.gettrace(); need(oldtrace is None,'already traced by another tool')
    try:
        sys.argv=[entryfile,'--cfg','g1','--train','--fold','G01','--receipt',str(receipt),'--smoke','4','--bs',str(batch)]
        sys.settrace(trace); runpy.run_path(entryfile,run_name='__main__')
    except ProbeEnd:
        pass
    finally:
        sys.settrace(oldtrace); sys.argv=argv
    need(stopped,'training did not stop at checkpoint boundary')
    need({x.name for x in out.iterdir()}=={'train.log','source_intake.json','first_source_batch.json'},'unexpected training artifacts')
    draw=read(out/'first_source_batch.json'); need(draw['n']==batch and len(draw['drawn_original_indices_sha256'])==64,'missing real first source batch')
    report={'status':'passed','flight':'G01','batch':batch,'steps':steps,'input_acceptance_sha256':ACCEPT_SHA,'bundle_sha256':BUNDLE_SHA,'smaller_receipt_sha256':larger_than,
            **info,'first_source_batch':draw,'pre_card':start_card,'disk_free_bytes_before':disk,'train_peak_alloc_bytes':torch.cuda.max_memory_allocated(),
            'train_peak_reserved_bytes':torch.cuda.max_memory_reserved(),'windows_samples':samples,'sampled_process_dedicated_max_bytes':max(s['dedicated_bytes'] for s in samples),
            'sampled_process_shared_max_bytes':max(s['shared_bytes'] for s in samples),'model_saved':False,'quality_evaluated':False}
    raw=json.dumps(report,separators=(',',':'),sort_keys=True).encode('utf-8'); dest=out/'GPU_PROBE.json'
    with dest.open('xb') as f: f.write(raw)
    need(dest.read_bytes()==raw,'probe receipt readback mismatch')
    print(json.dumps({'receipt_sha256':sha(raw),**report}),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--batch',type=int,choices=(1,2,4,8,16,32),default=1); run(ap.parse_args().batch)
