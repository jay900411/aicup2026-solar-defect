"""在資料主機單一命令中依序跑既有四步探針，每一級是獨立 Python 程序，退出才開下一級。

在本機以 --pack <全新檔名> 產生可經 stdin 送入的單檔。遠端 --run 或 --read-only 必選其一；任何安全檢查失敗即停、不重試。
"""
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

PROBE_B64 = None  # 封裝時只替換此行
PROBE_SHA = '98a38abe9521c1b95dadabe298d5b049f36eb8f81032710a672f9247842238d5'
B1_SHA = '7c356970b06a8d6d39b76843175575d19437f6686cacdc1e208835dd7697bb6e'
BUNDLE = '7c0986985dace30aa667dd02ef6e47e6036503ba0e2e23904f01dca978b1d253'
ACCEPT = 'a138e454e4a98b8fe2abc28cb14c3ce4afa12bf907999cd7e95158af26f193b9'
STEPS = (1,2,4,8,16,32)


def sha(b): return hashlib.sha256(b).hexdigest()

def need(ok, msg):
    if not ok: raise ValueError(msg)


def pack(dest):
    p=Path(__file__).resolve(); data=p.with_name('fold_refiner_gpu_probe.py').read_bytes(); need(sha(data)==PROBE_SHA,'unrecognised probe')
    src=p.read_text(encoding='utf-8'); mark='PROBE_B64 = None  # 封裝時只替換此行\n'
    need(src.count(mark)==1,'ambiguous bundle'); content=src.replace(mark,'PROBE_B64 = '+repr(base64.b64encode(data).decode('ascii'))+'\n').encode('utf-8')
    with dest.open('xb') as f: f.write(content)
    print('packed',sha(content))


def summary(parent, batch, prev, stdout=None):
    d=parent/f'smoke_4_b{batch}'
    need({p.name for p in d.iterdir()}=={'source_intake.json','first_source_batch.json','GPU_PROBE.json','train.log'},'unexpected or partial output')
    raw=(d/'GPU_PROBE.json').read_bytes(); dg=sha(raw); r=json.loads(raw)
    need((batch!=1 or dg==B1_SHA) and r['smaller_receipt_sha256']==prev,'broken probe chain')
    if stdout is not None:
        emitted=json.loads(stdout); need(emitted.pop('receipt_sha256')==dg and emitted==r,'stdout/disk mismatch')
    need(r['bundle_sha256']==BUNDLE and r['input_acceptance_sha256']==ACCEPT and r['status']=='passed' and r['flight']=='G01' and r['batch']==batch,'wrong run')
    need(not r['model_saved'] and not r['quality_evaluated'] and r['first_source_batch']['n']==batch and r['source_rows']==52938,'wrong scope')
    steps=r['steps']; need(len(steps)==4,'incomplete')
    for i,(s,lr) in enumerate(zip(steps,(.0002,.0002,.0001,0.),strict=True),1):
        need(s['step']==i and math.isclose(s['lr'],lr,rel_tol=0.,abs_tol=1e-12) and s['ema_equal'] and math.isfinite(s['loss_d']) and math.isfinite(s['loss_g']),'step receipt mismatch')
        need(set(s['parameters'])=={'generator_in','generator_out','discriminator','projection'},'missing monitored parameters')
        for v in s['parameters'].values(): need((v['changed']>0 and math.isfinite(v['delta_max']) and v['delta_max']>0) if lr else (v['changed']==v['delta_max']==0),'bad parameter delta')
    w=r['windows_samples']; shared=[z['shared_bytes'] for z in w]; ded=[z['dedicated_bytes'] for z in w]
    need([z['phase'] for z in w]==['initialised','after_1','after_2','after_3','after_4'] and max(ded)==r['sampled_process_dedicated_max_bytes'] and max(shared)==r['sampled_process_shared_max_bytes'],'bad Windows counters')
    need(max(shared)<=512*2**20 and max(shared)-shared[0]<=256*2**20 and min(z['card_free_mib'] for z in w)>=1024,'resource guard not met')
    return {'batch':batch,'sha256':dg,'free_at_start_mib':r['pre_card']['free_mib'],'alloc_gib':round(r['train_peak_alloc_bytes']/2**30,4),'reserved_gib':round(r['train_peak_reserved_bytes']/2**30,4),
            'dedicated_sampled_gib':round(max(ded)/2**30,4),'shared_mib':[round(min(shared)/2**20,2),round(max(shared)/2**20,2)],
            'seconds_by_step':[round(z['seconds'],4) for z in steps]},dg


def ramp(run):
    data=base64.b64decode(PROBE_B64,validate=True) if PROBE_B64 is not None else Path(__file__).with_name('fold_refiner_gpu_probe.py').read_bytes(); need(sha(data)==PROBE_SHA,'wrong child program')
    root=Path(sys.executable).parents[2]; parent=root/'runs/synth_keep/aicup_synth/gan2f_source_folds/G01'; prev=None; output=[]
    for b in STEPS:
        d=parent/f'smoke_4_b{b}'; printed=None
        if run and b!=1 and not d.exists():
            p=subprocess.run([sys.executable,'-I','-B','-X','utf8','-','--batch',str(b)],input=data,capture_output=True)
            if p.returncode: raise SystemExit(f'batch {b} stopped (rc={p.returncode}): '+p.stderr.decode('utf-8','replace')[-1400:])
            printed=p.stdout
        need(d.exists(),f'batch {b}: missing output'); row,prev=summary(parent,b,prev,printed); output.append(row); print(json.dumps(row),flush=True)
    print('verified_batches',','.join(str(row['batch']) for row in output),'probe_sha256',PROBE_SHA,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); g=p.add_mutually_exclusive_group(required=True); g.add_argument('--pack',type=Path); g.add_argument('--run',action='store_true'); g.add_argument('--read-only',action='store_true'); a=p.parse_args()
    if a.pack: pack(a.pack)
    else: ramp(a.run)
