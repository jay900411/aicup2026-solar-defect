# 用法：可在本檔前面加一行 JOB = {...} 指定要監看的工作（省略時監看 joint_mc3 r1），
# 經 stdin 送到 5090，以 `python -I -B -X utf8 -` 長時間執行（一條 SSH 工作階段，迴圈在遠端跑，不在本機反覆開連線）。
# 每 5 分鐘檢查、每 30 分鐘輸出一行 JSON。結束碼：
#   0 工作寫出 DONE（要再看 DONE 內的 exit）；2 出現磁碟錯誤，已停掉工作；4 工作程序消失卻沒有 DONE；3 超過時間上限。
import json, pathlib, re, subprocess, sys, time

JOB = globals().get('JOB') or {'log': 'logs/joint_mc3_r1_20261109.log', 'done': 'logs/joint_mc3_r1.DONE',
                               'procs': ['train_obb.py', 'build_joint_mc.py'], 'progress': r'^\d+/200\b', 'max_hours': 13}
ROOT = pathlib.Path(sys.executable).parents[2]
LOG, DONE = ROOT/JOB['log'], ROOT/JOB['done']
CHECK, REPORT, MAX = 300, 1800, JOB['max_hours'] * 3600
# 程序比對字串拆成兩半再拼回，避免比對到查詢指令本身（遠端手冊命令列陷阱 3）。
PAT = ' -or '.join("$_.CommandLine -like ('*' + '{}' + '{}*')".format(p[:len(p) // 2], p[len(p) // 2:]) for p in JOB['procs'])


def ps(cmd):
    r = subprocess.run(['powershell', '-NoProfile', '-NonInteractive', '-Command', cmd], capture_output=True,
                       text=True, encoding='cp950', errors='replace')
    return r.stdout.strip()


def disk_errors():
    out = ps("$b=(Get-CimInstance Win32_OperatingSystem).LastBootUpTime; @(Get-WinEvent -FilterHashtable @{LogName='System'; StartTime=$b} "
             "-ErrorAction SilentlyContinue | Where-Object { $_.ProviderName -match 'disk|Ntfs|stornvme|volmgr|storahci|nvme' -and $_.Level -le 3 -and $_.Level -ge 1 }).Count")
    return int(out) if out.isdigit() else -1


def job_pids():
    out = ps("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { " + PAT + " } | ForEach-Object { $_.ProcessId }")
    return [int(x) for x in out.split() if x.isdigit()]


def kill_job():
    return ps("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { " + PAT + " } | "
              "ForEach-Object { Stop-Process -Id $_.ProcessId -Force; 'killed ' + $_.ProcessId }")


def progress():
    try:
        text = LOG.read_bytes()[-300000:].decode('utf-8', errors='replace')
    except OSError as e:
        return f'log unreadable: {e}', []
    parts = [p.strip() for p in re.split(r'[\r\n]+', text) if p.strip()]
    marks = [p for p in parts if re.match(JOB['progress'], p)]
    errs = [p[:200] for p in parts if re.search(r'Traceback|OSError|CUDA out of memory|RuntimeError|Errno', p)]
    return (marks[-1][:150] if marks else (parts[-1][:150] if parts else '')), errs[-3:]


start = time.time(); last = 0.0
while True:
    now = time.time()
    errs = disk_errors()
    temps = ps("(Get-PhysicalDisk | Get-StorageReliabilityCounter | ForEach-Object { $_.Temperature }) -join ','")
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu,temperature.gpu', '--format=csv,noheader'],
                         capture_output=True, text=True).stdout.strip()
    prog, logerr = progress()
    done = DONE.read_text(errors='replace').strip() if DONE.exists() else None
    pids = job_pids()
    st = {'t': time.strftime('%m-%d %H:%M'), 'h': round((now - start) / 3600, 2), 'disk_errors': errs, 'ssd_temp': temps,
          'gpu': gpu, 'progress': prog, 'log_errors': logerr, 'pids': pids, 'done': done}
    if any(t.isdigit() and int(t) >= 75 for t in temps.split(',')):
        st['temp_warning'] = 'SSD >= 75C'
    if errs > 0:
        st['ALERT'] = 'disk errors since boot; stopping the job'; st['kill'] = kill_job()
        print(json.dumps(st, ensure_ascii=False), flush=True); sys.exit(2)
    if done:
        print(json.dumps(st, ensure_ascii=False), flush=True); sys.exit(0)
    if not pids and now - start > 600:
        st['ALERT'] = 'job process gone without DONE'
        print(json.dumps(st, ensure_ascii=False), flush=True); sys.exit(4)
    if now - last >= REPORT or 'temp_warning' in st:
        print(json.dumps(st, ensure_ascii=False), flush=True); last = now
    if now - start > MAX:
        st['note'] = 'monitor reached its time limit'; print(json.dumps(st, ensure_ascii=False), flush=True); sys.exit(3)
    time.sleep(CHECK)
