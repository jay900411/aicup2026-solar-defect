# 本機：把 driver_scale2.py 包成 5090 背景工作（code_releases/hardneg-fb291de/driver_scale2.py＋job_scale2.ps1），用 wmi_start.ps1 啟動。
import ast, base64, json, pathlib
J = pathlib.Path(__file__).resolve().parent
ACCT = '<HOST_ACCOUNT>'
src = (J / 'driver_scale2.py').read_text(encoding='utf-8')
ast.parse(src)
assert ACCT not in src
job = ('# job_scale2.ps1 - arm 4x (seeds 0-5) + 2gsxb control seeds 3-5 on LOFO G04/G03/G02, then 4x train-all x3. ASCII only.\r\n'
       # repo 版：根目錄先讀 SP_ROOT，沒設就往上找 envs\py311\python.exe（同 prep_2r4_deploy.py）。實際部署那次用的是寫死的根目錄，只留在本機 job 暫存，邏輯相同。
       "$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\\py311\\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }\r\n"
       "$env:PYTHONIOENCODING = 'utf-8'\r\n"
       '& "$Root\\envs\\py311\\python.exe" -B -X utf8 "$Root\\code_releases\\hardneg-fb291de\\driver_scale2.py"\r\n')
deploy = '''# 經 stdin 送到 5090：部署 driver_scale2.py＋job_scale2.ps1（已存在就拒絕），確認合併完成、沒有別的訓練在跑、輸出資料夾不存在，再背景啟動。
import base64, json, pathlib, subprocess, sys
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
FILES = json.loads(r"""__FILES__""")
for n in FILES:
    if (REL / n).exists():
        raise SystemExit('exists: ' + n)
if not (A / 'DONE_MERGE_SCALE').exists():
    raise SystemExit('merge not done')
for d in ('arm2b_4x', 'arm2b_2gsxbc'):
    if (A / d).exists():
        raise SystemExit('exists: ' + d)
PS = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -and $_.CommandLine -like '*train_cls*' } | Select-Object ProcessId | ConvertTo-Json -Compress")
r = subprocess.run(['powershell', '-NoProfile', '-Command', PS], capture_output=True, timeout=90).stdout.decode('utf-8', 'replace').strip()
if r:
    raise SystemExit('train_cls already running: ' + r)
for n, b in FILES.items():
    (REL / n).write_bytes(base64.b64decode(b)); print('wrote', n, (REL / n).stat().st_size)
r = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(REL / 'wmi_start.ps1'), '-Script', str(REL / 'job_scale2.ps1'), '-Log', str(A / 'scale2.log')], capture_output=True)
print('start rc', r.returncode, r.stdout.decode('utf-8', 'replace').strip()[-200:], r.stderr.decode('utf-8', 'replace').strip()[-300:])
'''.replace('__FILES__', json.dumps({'driver_scale2.py': base64.b64encode(src.encode('utf-8')).decode(), 'job_scale2.ps1': base64.b64encode(job.encode('ascii')).decode()}))
ast.parse(deploy)
(J / 'scale2_deploy_remote.py').write_text(deploy, encoding='utf-8')
print('ok')
