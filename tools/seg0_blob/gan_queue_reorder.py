# 本機（12/01）：產生 gan_queue_reorder_remote.py——重排 5090 上對抗式精修佇列，不碰正在跑的組。
#   (1) 找出舊的佇列驅動（python.exe、指令列以 gan_queue_driver.py 結尾、沒有參數），印出 PID 與啟動時間後結束它；
#       它開的子程序（第二階段三組）不會跟著結束（12/01 早上停舊網格驅動時，g1、g4 都還在跑，已驗過同樣情形）。
#   (2) 寫入新版 gan_queue_driver.py，用新順序與新佇列名啟動（WMI）：只放還沒開始的組，已有輸出資料夾的跳過。
#   (3) 確認第二階段三組仍在跑。
# 用法：python gan_queue_reorder.py <順序，如 g3,g4,g2> <佇列名，如 queue2>
import base64
import os
import pathlib
import sys

W = pathlib.Path(__file__).resolve().parents[2]
J = pathlib.Path(os.environ['AICUP_WORK']) / 'v20' / 'hn_r1'
order, qname = sys.argv[1], sys.argv[2]
drv = base64.b64encode((W / 'tools/seg0_blob/gan_queue_driver.py').read_bytes()).decode()
src = r'''# 經 stdin 送到 5090：重排對抗式精修佇列（不碰正在跑的組）。
import base64, json, pathlib, subprocess, sys, time
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / 'gan2f'
ORDER, QN = '__ORDER__', '__QN__'
if (A / (QN + '.log')).exists():
    raise SystemExit('queue name used: ' + QN)
def ps(q):
    return subprocess.run(['powershell', '-NoProfile', '-Command', q], capture_output=True, text=True).stdout.strip()
lst = ps("Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like '*gan_*' } | Select-Object ProcessId,CreationDate,CommandLine | ConvertTo-Json -Compress")
procs = json.loads(lst) if lst.startswith('[') else ([json.loads(lst)] if lst else [])
old = [p for p in procs if p['CommandLine'].rstrip().rstrip('"').endswith('gan_queue_driver.py')]
print('old drivers', [(p['ProcessId'], p['CreationDate']) for p in old])
print('gan procs', [(p['ProcessId'], p['CommandLine'][-60:]) for p in procs])
for p in old:
    ps(f"Stop-Process -Id {p['ProcessId']} -Force -ErrorAction SilentlyContinue")
time.sleep(3)
(REL / 'gan_queue_driver.py').write_bytes(base64.b64decode('__DRV__'))
ps1 = REL / f'job_gan_{QN}.ps1'
ps1.write_text("$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\\py311\\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }\r\n"
               "$env:PYTHONIOENCODING = 'utf-8'\r\n$env:HF_HOME = Join-Path $Root 'cache\\hf'\r\n"
               f'& "$Root\\envs\\py311\\python.exe" -B -X utf8 "$Root\\code_releases\\hardneg-fb291de\\gan_queue_driver.py" {ORDER} {QN}\r\n', encoding='ascii')
r = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(REL / 'wmi_start.ps1'), '-Script', str(ps1), '-Log', str(A / f'{QN}_job.log')], capture_output=True)
print('start rc', r.returncode, r.stdout.decode('utf-8', 'replace').strip()[-120:])
time.sleep(10)
lst = ps("Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like '*gan_*' } | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress")
procs = json.loads(lst) if lst.startswith('[') else ([json.loads(lst)] if lst else [])
print('after', [(p['ProcessId'], p['CommandLine'][-70:]) for p in procs])
'''
src = src.replace('__ORDER__', order).replace('__QN__', qname).replace('__DRV__', drv)
out = J / 'gan_queue_reorder_remote.py'
out.write_text(src, encoding='utf-8'); print(out)
