# 本機：產生部署腳本 gan_cond_deploy_remote.py（經 stdin 送到 5090）——把第二階段的 gan_refine_cond.py、gan_pools.json、
#   最新的 gan_refine_2f.py（第二階段要讀它的類別）寫進 code_releases/hardneg-fb291de/。只寫檔、不啟動。
#   另產生 gan_cond_job_remote.py：用 WMI 派生背景工作跑指定的設定清單（每組一個行程；同一批並行），已存在就拒絕。
# 用法：AICUP_WORK=... python gan_cond_deploy.py
import base64
import json
import os
import pathlib

W = pathlib.Path(__file__).resolve().parents[2]
J = pathlib.Path(os.environ['AICUP_WORK']) / 'v20' / 'hn_r1'
files = {'gan_refine_cond.py': (W / 'tools/seg0_blob/gan_refine_cond.py').read_bytes(),
         'gan_refine_2f.py': (W / 'tools/seg0_blob/gan_refine_2f.py').read_bytes(),
         'gan_pools.json': (J / 'gan_pools.json').read_bytes(),
         'gan_queue_driver.py': (W / 'tools/seg0_blob/gan_queue_driver.py').read_bytes()}
deploy = '''# 經 stdin 送到 5090：寫入第二階段程式與素材清單（不啟動）。gan_refine_2f.py 若和現有的不同就拒絕（避免改到正在跑的第一階段用的版本）。
import base64, hashlib, json, pathlib, sys
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
FILES = json.loads(r"""__FILES__""")
cur = (REL / 'gan_refine_2f.py').read_bytes()
new = base64.b64decode(FILES['gan_refine_2f.py'])
if hashlib.md5(cur).hexdigest() != hashlib.md5(new).hexdigest():
    raise SystemExit('gan_refine_2f.py differs from deployed copy')
for n, b in FILES.items():
    if n == 'gan_refine_2f.py':
        continue
    (REL / n).write_bytes(base64.b64decode(b)); print('wrote', n, (REL / n).stat().st_size)
'''.replace('__FILES__', json.dumps({k: base64.b64encode(v).decode() for k, v in files.items()}))
(J / 'gan_cond_deploy_remote.py').write_text(deploy, encoding='utf-8')
job_tmpl = '''# 經 stdin 送到 5090：用 WMI 派生第二階段背景工作。CONFIGS＝[[名稱, NCE 權重, 步數], ...]，同一份清單的各組並行。已存在就拒絕。
import json, pathlib, subprocess, sys
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / 'gan2f'
CONFIGS = json.loads(r"""__CONFIGS__""")
INIT = '__INIT__'
for name, lam, iters in CONFIGS:
    if (A / ('cond_' + name)).exists():
        raise SystemExit('exists: cond_' + name)
for name, lam, iters in CONFIGS:
    ps1 = REL / f'job_cond_{name}.ps1'
    ps1.write_text("$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\\\\py311\\\\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }\\r\\n"
                   "$env:PYTHONIOENCODING = 'utf-8'\\r\\n$env:HF_HOME = Join-Path $Root 'cache\\\\hf'\\r\\n"
                   f'& "$Root\\\\envs\\\\py311\\\\python.exe" -B -X utf8 "$Root\\\\code_releases\\\\hardneg-fb291de\\\\gan_refine_cond.py" --cfg {name} --init {INIT} --lam-nce {lam} --iters {iters}\\r\\n', encoding='ascii')
    r = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(REL / 'wmi_start.ps1'), '-Script', str(ps1), '-Log', str(A / f'cond_{name}.job.log')], capture_output=True)
    print(name, 'start rc', r.returncode, r.stdout.decode('utf-8', 'replace').strip()[-120:], r.stderr.decode('utf-8', 'replace').strip()[-200:])
'''
(J / 'gan_cond_job_template.py').write_text(job_tmpl, encoding='utf-8')
# 佇列啟動：寫 job_gan_queue.ps1，用 WMI 派生 gan_queue_driver.py；已有佇列在跑（queue.log 有 start 且沒有 DONE_QUEUE）就拒絕。
qstart = '''# 經 stdin 送到 5090：用 WMI 派生對抗式精修的工作佇列（gan_queue_driver.py）。已在跑或已完成就拒絕。
import pathlib, subprocess, sys
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / 'gan2f'
if (A / 'DONE_QUEUE').exists() or (A / 'queue.log').exists():
    raise SystemExit('queue already started: ' + str(A / 'queue.log'))
# 只數 python.exe（查詢用的 powershell 自己的指令列也含這串字，不篩名稱會數到自己）
r = subprocess.run(['powershell', '-NoProfile', '-Command', "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like '*gan_queue_driver.py*' } | Measure-Object | Select-Object -ExpandProperty Count"], capture_output=True, text=True)
if r.stdout.strip() not in ('', '0'):
    raise SystemExit('queue driver already running')
ps1 = REL / 'job_gan_queue.ps1'
ps1.write_text("$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\\\\py311\\\\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }\\r\\n"
               "$env:PYTHONIOENCODING = 'utf-8'\\r\\n$env:HF_HOME = Join-Path $Root 'cache\\\\hf'\\r\\n"
               '& "$Root\\\\envs\\\\py311\\\\python.exe" -B -X utf8 "$Root\\\\code_releases\\\\hardneg-fb291de\\\\gan_queue_driver.py"\\r\\n', encoding='ascii')
r = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(REL / 'wmi_start.ps1'), '-Script', str(ps1), '-Log', str(A / 'queue_job.log')], capture_output=True)
print('start rc', r.returncode, r.stdout.decode('utf-8', 'replace').strip()[-160:], r.stderr.decode('utf-8', 'replace').strip()[-200:])
'''
(J / 'gan_queue_start_remote.py').write_text(qstart, encoding='utf-8')
print('ok', {k: len(v) for k, v in files.items()})
