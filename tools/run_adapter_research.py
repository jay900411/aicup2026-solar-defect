#!/usr/bin/env python3
"""序列執行正式 VLM adapter 研究；任一步失敗即停止，不自動重試。"""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=False)
    code=Path(__file__).resolve().parents[1]
    os.environ.update(HF_HOME=str(a.root/'cache/hf'),TORCH_HOME=str(a.root/'cache/torch'),HF_HUB_OFFLINE='1',
                      TEMP=str(a.root/'cache/tmp'),TMP=str(a.root/'cache/tmp'),PYTHONUTF8='1')
    state={'status':'running','started':datetime.datetime.now().isoformat(),'completed_stages':[]}
    def save():
        temp=a.out/'status.pending.json'; temp.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8'); temp.replace(a.out/'status.json')
    def run(stage,script,args,child=None):
        state.update(stage=stage,stage_started=datetime.datetime.now().isoformat(),child_status=str(child/'status.json') if child else None)
        save(); print('[research-start]',stage,flush=True)
        cmd=[sys.executable,'-I','-X','utf8',str(code/script)]+list(map(str,args))
        with (a.out/(stage+'.log')).open('x',encoding='utf-8') as log:
            result=subprocess.run(cmd,cwd=code,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            tail='\n'.join((a.out/(stage+'.log')).read_text(encoding='utf-8',errors='replace').splitlines()[-30:])
            print(tail,flush=True)
            raise RuntimeError(f'{stage} failed exit={result.returncode}')
        state['completed_stages'].append(stage); save(); print('[research-done]',stage,flush=True)
    try:
        smoke=a.out/'smoke_A'
        run('smoke','tools/train_vlm_adapter.py',['--root',a.root,'--out',smoke,'--fold','A','--accum',2,'--max-steps',2],smoke)
        data=a.out/'detector_A'
        run('prepare_A','tools/prepare_groupa_eval.py',['--root',a.root,'--out',data])
        frozen=a.out/'frozen_pred_A'
        run('frozen_pred_A','tools/eval_vlm_adapter.py',['--root',a.root,'--out',frozen,'--fold','A',
            '--det-eo',data/'det_eo.json','--det-ir',data/'det_ir.json'],frozen)
        for fold in ('A','B','C'):
            train=a.out/('train_'+fold)
            run('train_'+fold,'tools/train_vlm_adapter.py',['--root',a.root,'--out',train,'--fold',fold],train)
            ev=a.out/('adapter_gt_'+fold)
            run('adapter_gt_'+fold,'tools/eval_vlm_adapter.py',['--root',a.root,'--out',ev,'--fold',fold,'--adapter',train/'adapter'],ev)
            if fold=='A':
                pred=a.out/'adapter_pred_A'
                run('adapter_pred_A','tools/eval_vlm_adapter.py',['--root',a.root,'--out',pred,'--fold','A','--adapter',train/'adapter',
                    '--det-eo',data/'det_eo.json','--det-ir',data/'det_ir.json'],pred)
                run('e2e_A','tools/eval_vlm_e2e.py',['--root',a.root,'--data',data,'--frozen',frozen,'--adapter',pred,'--out',a.out/'e2e_A.json'])
        frozen_ir=a.out/'frozen_gt_IR_all'
        run('frozen_gt_IR_all','tools/eval_vlm_adapter.py',['--root',a.root,'--out',frozen_ir,'--fold','ALL','--mods','IR'],frozen_ir)
        state.update(status='completed',finished=datetime.datetime.now().isoformat(),child_status=None)
        save(); print('[research-complete]',str(a.out),flush=True)
    except BaseException as exc:
        state.update(status='failed',error=str(exc),traceback=traceback.format_exc(),finished=datetime.datetime.now().isoformat())
        save(); raise


if __name__=='__main__': main()
