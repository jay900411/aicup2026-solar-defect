"""顯式、限一次的資源中斷復原。原失敗目錄只讀；只在新目錄跑已登記的兩個缺件，不自動等待後啟動。"""
import argparse
import ast
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import gray_label_study as original
from gray_label_study import need, sha


def compact(v):return json.dumps(v,sort_keys=True,separators=(',',':')).encode()

def validate_contract(p,a):
    original.validate_plan(p)
    need(a['attempt']=='gray_official_pair_suffix_r1' and a['original_attempt_success'] is False,'不允許改寫原嘗試身分或狀態')
    need(a['original_study']==p['study'] and a['original_out']==p['out'] and a['out']==p['out']+'_recovery1','復原輸出須為獨立指定目錄')
    need(a['original_control']=='grayofficial-e1f251dba95e' and a['original_log']=='logs/gray_official_pair_v1.log','來源不符')
    need(a['original_marker']=='DONE exit=1 stage=examples_f4_s0' and a['success_marker']=='DONE exit=0 stage=frozen_suffix_pair','兩個嘗試的標記不可混用')
    need(a['suffix']==p['sequence'][-2:]==[[4,'examples'],[4,'direct']],'只允許登記的最後兩項且順序不變')
    need(set(a['frozen'])=={f'{m}_f{f}_s0' for f,m in p['sequence'][:-2]} and sha(compact(a['frozen']))==a['frozen_set_sha256'],'已封存的完整前綴不符')

def check_original(root,p,raw,a):
    validate_contract(p,a);old=root/p['out']
    need((old/'plan.json').read_bytes()==raw and sha(raw)==a['original_plan_sha256'],'原登記內容改變')
    marker=(old/'DONE').read_bytes();need(marker.decode('ascii').strip()==a['original_marker'] and sha(marker)==a['original_marker_sha256'],'原失敗標記改變')
    need(sha((root/a['original_log']).read_bytes())==a['original_log_sha256'],'原控制紀錄改變')
    need(not (old/'comparison.json').exists() and not (old/'outputs.sha256.json').exists(),'原目錄不應產生完整判讀或正常整批收據')
    paths={x.parent.name:x for x in old.glob('*/result.json')};need(set(paths)==set(a['frozen']),'原成員不符，即使同數也不收')
    need(all(not (old/f'{m}_f{f}_s0').exists() for f,m in a['suffix']),'原本缺的目錄已被改動')
    for name,path in paths.items():
        need(path.resolve()==old.resolve()/name/'result.json' and not path.is_symlink() and sha(path.read_bytes())==a['frozen'][name],name+' 原始路徑或指紋不符')

def suffix_command(root,p,a,mode,fold):
    validate_contract(p,a);need([fold,mode] in a['suffix'],'不是缺少的登記成員')
    cmd=original.train_command(root,p,mode,fold);i=cmd.index('--out')+1;name=f'{mode}_f{fold}_s0'
    need(Path(cmd[i])==Path(p['out'])/name,'原命令輸出不符');cmd[i]=str(Path(a['out'])/name);return cmd

def validate_window(samples,p,now):
    need(isinstance(samples,list) and len(samples)>=3,'需要三次容量觀察')
    samples=samples[-3:]; stamps=[datetime.fromisoformat(x['observed']) for x in samples]
    need(all(295<=(b-a).total_seconds()<=425 for a,b in zip(stamps,stamps[1:])) and 0<=(now-stamps[-1]).total_seconds()<=900,'容量觀察過密、不連續或已過期')
    need(all(x['can_review'] is True and x['free_mib']>=p['start_free_mib'] and x['util_pct']<=20 and x['project_trainers']==0 for x in samples),'觀察中未持續達到原資源條件')

def complete_sources(root,p,raw,a,araw):
    check_original(root,p,raw,a);old=root/p['out'];new=root/a['out'];seen={x.parent.name:x for x in new.glob('*/result.json')}
    need((new/'original-plan.json').read_bytes()==raw and (new/'recovery-plan.json').read_bytes()==araw,'復原登記內容不符')
    need((new/'DONE').read_text(encoding='ascii').strip()==a['success_marker'],'補跑未正常完成')
    names={f'{m}_f{f}_s0' for f,m in a['suffix']};d=json.loads((new/'outputs.sha256.json').read_bytes())
    need(set(seen)==set(d)==names,'補跑必須恰為兩個缺件')
    for k,v in seen.items():
        need(v.resolve()==new.resolve()/k/'result.json' and not v.is_symlink() and sha(v.read_bytes())==d[k],k+' 補跑實際路徑或檔案指紋不符')
    folders={**{n:old/n for n in a['frozen']},**{n:new/n for n in names}};dig={**a['frozen'],**d}
    need(set(folders)==set(dig)==original.expected_names(p),'兩次嘗試的聯集不符');return folders,dig

def load_specs(root,spec,expected):
    araw=spec.read_bytes();need(sha(araw)==expected,'補跑附約指紋不符');a=json.loads(araw)
    need(a['original_control']=='grayofficial-e1f251dba95e','原控制快照不符');ctl=root/'code_releases'/a['original_control']
    b=(ctl/'bundle.json').read_bytes();need(sha(b)==a['original_control_bundle_sha256'],'原控制套件指紋不符');bundle=json.loads(b)
    for n,h in bundle.items():need(sha((ctl/n).read_bytes())==h,'原控制檔已改變：'+n)
    need(sha(Path(original.__file__).read_bytes())==bundle['gray_label_study.py'],'共用的原啟動與保護碼已改變')
    # 評估規則不得以復原為由更動：原版與此版的四項數學／表頭驗收及平均函式應為同一份 AST。
    def kernels(path):
        wanted={'avg','measure','compare','prior_entities','check_training'}
        d={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef) and n.name in wanted}
        need(set(d)==wanted,'判讀核缺失');return d
    need(kernels(ctl/'gray_label_study_readout.py')==kernels(Path(__file__).resolve().with_name('gray_label_study_readout.py')),'數學或訓練驗收改變')
    p,raw=original.load_and_check(root,ctl/'gray_official_pair.json',a['original_plan_sha256']);check_original(root,p,raw,a)
    return p,raw,a,araw

def run_suffix(root,p,raw,a,araw,window):
    validate_window(window,p,datetime.now());dest=root/a['out'];need(not dest.exists(),'補跑目錄已存在，拒絕覆寫或再續跑')
    free=original.check_start(root,p);dest.mkdir(parents=True,exist_ok=False)
    (dest/'original-plan.json').write_bytes(raw);(dest/'recovery-plan.json').write_bytes(araw);(dest/'resource-window.json').write_bytes(compact(window))
    env={**os.environ,'SP_ROOT':str(root),'TMP':str(root/'cache/tmp'),'TEMP':str(root/'cache/tmp'),'HF_HOME':str(root/'cache/hf'),'TORCH_HOME':str(root/'cache/torch'),
         'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8'}
    print(f'RECOVERY_START free_mib={free} old_status=failed frozen=6 pending=2',flush=True); dig={};stage='preflight';begin=time.monotonic()
    try:
        for f,m in a['suffix']:
            name=f'{m}_f{f}_s0';stage=name
            if dig:time.sleep(3)
            free=original.check_start(root,p);cmd=suffix_command(root,p,a,m,f);need(not (dest/name).exists(),'成員已存在')
            print(f'RECOVERY_RUN {name} {datetime.now().isoformat(timespec="seconds")} free_mib={free}',flush=True)
            with (dest/(name+'.log')).open('xb') as log:
                child=subprocess.Popen(cmd,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT);last=time.monotonic()
                try:
                    while child.poll() is None:
                        try:child.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            cur,_=original.gpu();need(cur>=p['running_free_mib'],f'整卡只剩 {cur} MiB，停止自己的補跑程序')
                            need(time.monotonic()-begin<10800,'本次有界補跑超過三小時，停止自己的程序')
                            if time.monotonic()-last>=600:
                                print(f'RECOVERY_HEARTBEAT {name} {datetime.now().isoformat(timespec="seconds")}',flush=True);last=time.monotonic()
                finally:
                    if child.poll() is None:original.stop_own(child,root,cmd)
            need(child.returncode==0,f'{name} 退出碼 {child.returncode}');result=dest/name/'result.json'
            need(result.is_file() and result.stat().st_size>0,'缺正式補跑輸出');dig[name]=sha(result.read_bytes());print('RECOVERY_RECEIPT',name,len(dig),flush=True)
        check_original(root,p,raw,a)
        need(set(dig)=={x.parent.name for x in dest.glob('*/result.json')}=={f'{m}_f{f}_s0' for f,m in a['suffix']},'補跑成員不符')
        with (dest/'outputs.sha256.json').open('x',encoding='utf-8') as h:json.dump(dig,h,sort_keys=True)
        with (dest/'DONE').open('x',encoding='ascii') as h:h.write(a['success_marker']+'\n')
        print('RECOVERY_PAIR_COMPLETE original_attempt_still_failed',flush=True)
    except Exception:
        if not (dest/'DONE').exists():
            with (dest/'DONE').open('x',encoding='ascii') as h:h.write(f'DONE exit=1 stage={stage}\n')
        raise

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--spec',required=True);ap.add_argument('--spec-sha256',required=True)
    group=ap.add_mutually_exclusive_group(required=True);group.add_argument('--audit-only',action='store_true');group.add_argument('--run-new-attempt',action='store_true');group.add_argument('--readout-recovery',action='store_true');a=ap.parse_args()
    root=Path(os.environ.get('SP_ROOT') or Path(sys.executable).parents[2]).resolve();p,raw,rec,araw=load_specs(root,Path(a.spec),a.spec_sha256)
    dest=root/rec['out']
    if a.audit_only:
        print('AUDIT_ONLY original_failure_retained six_hashes_match suffix=',rec['suffix'],'new_directory_exists=',dest.exists(),'no launch');return
    if a.run_new_attempt:
        run_suffix(root,p,raw,rec,araw,json.load(sys.stdin));return
    from gray_label_study_readout import _read_verified_sources
    folders,dig=complete_sources(root,p,raw,rec,araw)
    prov={'attempt':rec['attempt'],'kind':'two_attempt_recovery','original_attempt_success':False,'original_marker':rec['original_marker'],
          'original_log_sha256':rec['original_log_sha256'],'recovery_plan_sha256':sha(araw),'sources':{n:str(v.relative_to(root).as_posix()) for n,v in folders.items()}}
    _read_verified_sources(root,p,raw,dest/'comparison-recovery.json',folders,dig,recovery=prov)

if __name__=='__main__':main()
