# 本機：產生 gan_arm_deploy_remote.py（經 stdin 送到 5090）——部署並用 WMI 啟動臂 2fgan 的分類器訓練（driver_arm2fgan.py）。
#   拒絕條件：精修資料還沒完成（merged2f_s61gan/DONE_REFINE）、已有 DONE_ARM2B、已有同名驅動在跑（只數 python.exe）、可用顯存 <6 GB。
# 用法：AICUP_WORK=... python gan_arm_deploy.py [精修資料夾名 臂名]（預設 merged2f_s61gan 2fgan；12/01 07:56 起第二版 merged2f_s61ganall 2fganall）
import base64
import os
import pathlib
import sys

W = pathlib.Path(__file__).resolve().parents[2]
J = pathlib.Path(os.environ['AICUP_WORK']) / 'v20' / 'hn_r1'
drv = base64.b64encode((W / 'tools/seg0_blob/driver_arm2fgan.py').read_bytes()).decode()
SIMNAME = sys.argv[1] if len(sys.argv) > 1 else 'merged2f_s61gan'
VAR = sys.argv[2] if len(sys.argv) > 2 else '2fgan'
src = r'''# 經 stdin 送到 5090：部署並啟動臂 2fgan 分類器訓練。
import base64, pathlib, subprocess, sys
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
SIMNAME, VAR = '__SIM__', '__VAR__'
if not (A / SIMNAME / 'DONE_REFINE').exists():
    raise SystemExit('refine not done')
if (A / f'arm2b_{VAR}').exists():
    raise SystemExit('output dir exists: arm2b_' + VAR)
def ps(q):
    return subprocess.run(['powershell', '-NoProfile', '-Command', q], capture_output=True, text=True).stdout.strip()
if ps("Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like '*driver_arm2fgan.py*' } | Measure-Object | Select-Object -ExpandProperty Count") not in ('', '0'):
    raise SystemExit('driver already running')
u, t = [float(x) for x in subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip().splitlines()[0].split(',')[:2]]
print('free GB', round((t - u) / 1024, 1))
if (t - u) / 1024 < 6:
    raise SystemExit('not enough free VRAM')
(REL / 'driver_arm2fgan.py').write_bytes(base64.b64decode('__DRV__'))
ps1 = REL / f'job_arm{VAR}.ps1'
ps1.write_text("$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\\py311\\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }\r\n"
               "$env:PYTHONIOENCODING = 'utf-8'\r\n"
               f'& "$Root\\envs\\py311\\python.exe" -B -X utf8 "$Root\\code_releases\\hardneg-fb291de\\driver_arm2fgan.py" {SIMNAME} {VAR}\r\n', encoding='ascii')
(A / f'arm2b_{VAR}').mkdir()
r = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(REL / 'wmi_start.ps1'), '-Script', str(ps1), '-Log', str(A / f'arm2b_{VAR}' / 'driver.log')], capture_output=True)
print('start rc', r.returncode, r.stdout.decode('utf-8', 'replace').strip()[-120:], r.stderr.decode('utf-8', 'replace').strip()[-200:])
'''
(J / 'gan_arm_deploy_remote.py').write_text(src.replace('__DRV__', drv).replace('__SIM__', SIMNAME).replace('__VAR__', VAR), encoding='utf-8')
print('ok')
