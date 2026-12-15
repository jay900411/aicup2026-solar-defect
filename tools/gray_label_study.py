"""依已登記的 JSON 逐折、逐臂啟動正式灰階辨識比較。先核輸入與共享資源；不讀中途的辨識成績。"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

MODES = ('direct', 'examples')
REQUIRED = {(f, mode) for f in (1, 2, 3, 4) for mode in MODES}

def need(ok, message):
    if not ok:
        raise ValueError(message)

def sha(data): return hashlib.sha256(data).hexdigest()

def expected_names(p): return {f'{mode}_f{f}_s0' for f, mode in p['sequence']}

def validate_plan(p):
    seq = p['sequence']; a = p['args']
    need(len(seq) == 8 and {(f, mode) for f,mode in seq} == REQUIRED, '正式成員須為兩臂各四折')
    need(p['out'] == 'runs/research_20261203/vlm_gray_labels/study_v1' and p['study'] == 'gray_official_pair_v1', '不是登記結果目錄')
    need(a == {'epochs':3,'neg_per_pos':6,'pos_balance':'none','seed':0,'micro':4,'accum':4,'batch_infer':4,'lr':1e-4,'r':16,'max_steps':0,'eval_limit':0}, '正式配方不能換成短測或其他參數')
    need(p['false_calls'] == 53 and p['margin'] == '1/10' and p['alpha'] == '1/60' and p['comparison_cnn']=='C3e', '判準不符登記')
    need(p['start_free_mib'] == 24427 and p['running_free_mib'] == 2048, '顯存保留量不符登記')

def require_complete(marker, names, p):
    need(marker == 'DONE exit=0 stage=full', '沒有正常完成標記')
    need(set(names) == expected_names(p), '正式結果成員不符，即使總數相同也不採用')

def train_command(root, plan, mode, fold, python=sys.executable):
    need((fold,mode) in REQUIRED, '未知的正式成員')
    trainer = root/'code_releases'/plan['trainer_release']/'vlm_train_ir_gray.py'
    out = Path(plan['out'])/f'{mode}_f{fold}_s0'
    cmd = [python,'-I','-B','-u','-X','utf8',str(trainer),'--code',str(root/plan['code']),
           '--split-json',str(root/plan['split']),'--entity-json',str(root/plan['entities']),
           '--fold',str(fold),'--question',mode,'--out',str(out)]
    for key, val in plan['args'].items(): cmd.extend(['--'+key.replace('_','-'),str(val)])
    return cmd

def load_and_check(root, path, digest):
    raw=path.read_bytes(); need(sha(raw)==digest,'登記檔指紋不符'); p=json.loads(raw); validate_plan(p)
    for rel, expected in p['inputs_sha256'].items():
        need(sha((root/rel).read_bytes())==expected,f'輸入指紋不符：{rel}')
    rel=root/'code_releases'/p['trainer_release']; bundle=json.loads((rel/'bundle.json').read_bytes())
    need(set(bundle)=={'vlm_train_ir_gray.py','gray_label_packet.py','gray_label_refs.py'},'訓練快照成員不符')
    for name, expected in bundle.items(): need(sha((rel/name).read_bytes())==expected,'訓練快照內容不符：'+name)
    return p,raw

def gpu():
    cmd=['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits']
    lines=subprocess.run(cmd,capture_output=True,text=True,check=True,timeout=15).stdout.strip().splitlines()
    need(len(lines)==1,'只適用單一已量測的 GPU'); idx,free,util=map(int,lines[0].split(','));need(idx==0,'裝置不符');return free,util

def trainers():
    import psutil
    me=psutil.Process(); excluded={me.pid,*(p.pid for p in me.parents())}; count=0
    for p in psutil.process_iter(['name']):
        if (p.info['name'] or '').lower()!='python.exe' or p.pid in excluded: continue
        try:
            if os.path.normcase(p.exe())==os.path.normcase(sys.executable) and any(Path(s).name in ('vlm_train_ir_gray.py','train_cls.py','vlm_train_ir_hardneg.py') for s in p.cmdline()): count+=1
        except (psutil.NoSuchProcess,psutil.AccessDenied): continue
    return count

def stop_own(child,root,cmd):
    import psutil
    if child.poll() is not None: return
    me=psutil.Process(); p=psutil.Process(child.pid); args=p.cmdline()
    need(p.ppid()==me.pid and p.pid not in {me.pid,*(v.pid for v in me.parents())} and os.path.normcase(p.exe())==os.path.normcase(sys.executable)
         and os.path.normcase(p.cwd())==os.path.normcase(str(root)) and cmd[6] in args and '--out' in args
         and args[args.index('--out')+1]==cmd[cmd.index('--out')+1], '未能核對自己的子程序，不終止')
    child.terminate(); child.wait(timeout=25)

def check_start(root,p):
    need(shutil.disk_usage(root).free>2**30,'資料碟剩餘不足 1 GiB'); need(trainers()==0,'已有專案訓練程序')
    free,util=gpu();need(free>=p['start_free_mib'] and util<=20,f'共享卡不足以開新折：free={free} MiB、util={util}%');return free

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--plan',required=True);ap.add_argument('--plan-sha256',required=True)
    act=ap.add_mutually_exclusive_group(required=True);act.add_argument('--check-only',action='store_true');act.add_argument('--run',action='store_true');a=ap.parse_args()
    root=Path(os.environ.get('SP_ROOT') or Path(sys.executable).parents[2]).resolve(); path=Path(a.plan)
    p,raw=load_and_check(root,path,a.plan_sha256); dest=root/p['out']
    need((root/'logs/vlm_gray4.DONE').read_text(encoding='ascii').strip()=='DONE exit=0 stage=full','前一個灰階工作未正常結束')
    need(not dest.exists(),'正式目錄已存在；不覆寫、不自動續跑或略過成員')
    if a.check_only:
        need(not (root/'logs/gray_official_pair_v1.log').exists(),'正式紀錄已存在，不能覆寫')
    free=check_start(root,p);print(f'[preflight] plan={a.plan_sha256} members=8 free_mib={free} dry={a.check_only}',flush=True)
    if a.check_only: return
    dest.mkdir(parents=True,exist_ok=False); (dest/'plan.json').write_bytes(raw)
    env={**os.environ,'SP_ROOT':str(root),'TEMP':str(root/'cache/tmp'),'TMP':str(root/'cache/tmp'),'HF_HOME':str(root/'cache/hf'),'TORCH_HOME':str(root/'cache/torch'),
         'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8'}
    receipts={};stage='preflight'
    try:
        for fold,mode in p['sequence']:
            name=f'{mode}_f{fold}_s0';stage=name
            if receipts: time.sleep(3)  # 不用前一折退出前的瞬時利用率當成別人的新工作
            free=check_start(root,p);need(not (dest/name).exists(),'單折目錄已存在')
            cmd=train_command(root,p,mode,fold);print(f'[run] {mode} fold {fold} {datetime.now().isoformat(timespec="seconds")} free_mib={free}',flush=True)
            child=subprocess.Popen(cmd,cwd=root,env=env,stdin=subprocess.DEVNULL,stderr=subprocess.STDOUT)
            try:
                while child.poll() is None:
                    try: child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        cur,_=gpu();need(cur>=p['running_free_mib'],f'整卡剩餘量降至 {cur} MiB，停止本次自己的程序')
            finally:
                if child.poll() is None: stop_own(child,root,cmd)
            need(child.returncode==0,f'{name} 退出碼 {child.returncode}')
            result=dest/name/'result.json';need(result.is_file() and result.stat().st_size>0,'缺少單折輸出')
            receipts[name]=sha(result.read_bytes());print(f'[receipt] {name} count={len(receipts)}',flush=True)
        require_complete('DONE exit=0 stage=full',{x.parent.name for x in dest.glob('*/result.json')},p)
        with (dest/'outputs.sha256.json').open('x',encoding='utf-8') as h: json.dump(receipts,h,sort_keys=True)
        with (dest/'DONE').open('x',encoding='ascii') as h: h.write('DONE exit=0 stage=full\n')
        print('[exit] DONE exit=0 stage=full',flush=True)
    except Exception:
        if not (dest/'DONE').exists():
            with (dest/'DONE').open('x',encoding='ascii') as h: h.write(f'DONE exit=1 stage={stage}\n')
        raise

if __name__=='__main__': main()
