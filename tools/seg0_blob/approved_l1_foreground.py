"""選定附著式前景運算後，一次性執行已封存的普通 Python 分類工作。不執行 PowerShell 腳本、不變更政策。
入口只接受特定的已準備圖包；鎖或任何工作證據存在即停止，不自動重試。
"""
import hashlib,json,os,subprocess,sys
from pathlib import Path

TAG='solar-hotspot-bb7fbae48eee'
PREP='05032f126bbdf683d3d8324511a019391af77c97c240594a8dda186a722e4a75'

def run():
    root=Path(sys.executable).parents[2];rel=root/'code_releases'/TAG;area=root/'runs/research_20261202/solar_hotspot_L1_224_v1'; sha=lambda b:hashlib.sha256(b).hexdigest();read=lambda n:json.loads((area/n).read_bytes())
    bundle=(rel/'bundle.json').read_bytes();h=sha(bundle)
    if TAG!='solar-hotspot-'+h[:12] or any(sha((rel/n).read_bytes())!=v for n,v in json.loads(bundle).items()):raise ValueError('release changed')
    if sha((area/'prepared.json').read_bytes())!=PREP or read('launch.json')!={'release':h,'prepared':PREP} or read('state.json')['status']!='launching':raise ValueError('unexpected job history')
    if any((area/n).exists() for n in ('worker.json','worker.log','launched.json','trained.json','foreground.json')) or any((area/f'{arm}_s{i}').exists() for arm in ('source','approved') for i in (0,1,2)):raise ValueError('worker evidence already exists; do not relaunch')
    # 只查本工作名稱，不回傳其他帳號的命令列或作業。之後還有 worker.json 的排他建立。
    query="@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -match 'approved_l1_(job|run)\\.py' }).Count"
    if int(subprocess.check_output(['powershell','-NoProfile','-Command',query],text=True,timeout=25).strip())!=0:raise ValueError('classifier or supervisor still active')
    with (area/'foreground.json').open('x',encoding='utf-8') as f:json.dump({'mode':'attached SSH / ordinary Python','approval':'已選定前景執行分類器','previous_attempt':'WMI not confirmed; no worker or run found','prepared':PREP,'release':h,'pid':os.getpid()},f,ensure_ascii=False)
    sys.path.insert(0,str(rel));from approved_l1_job import worker
    print('ordinary foreground Python; existing job identities checked',flush=True);worker();print(json.dumps(read('state.json')),flush=True)

if __name__=='__main__':run()
