# 本機：產生部署腳本 gan_refine_deploy_remote.py（經 stdin 送到 5090）——寫入 code_releases/hardneg-fb291de/ 的
#   gan_refine_2f.py、seg0_frames.json、gan_grid_driver.py、job_gan_grid.ps1，再用 wmi_start.ps1 派生背景工作（斷線不會被砍）。
# 網格與挑法見 docs/spec/gan-refiner-seg0.md「產生器的評估與挑選」。已存在就拒絕；確認沒有別的 gan_refine 在跑。
import base64
import json
import os
import pathlib

W = pathlib.Path(__file__).resolve().parents[2]
J = pathlib.Path(os.environ['AICUP_WORK']) / 'v20' / 'hn_r1'
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
seg0 = sorted(pathlib.Path(f).stem for s in segs if s['seg'] == 0 for f in s['frames'])
# 12/01 改：四組並行時每組實際占 5～14 GB 顯存，整卡爆掉、11.6 GB 被擠到系統記憶體（慢約 10 倍）→ 改成兩組一批、依序跑。
# 第一批 g1＋g4（比容量），第二批 g2＋g3（比內容約束強弱）。
GRID = [[('g1', 64, 9, 1.0, 5.0), ('g4', 96, 12, 1.0, 5.0)], [('g2', 64, 9, 1.0, 0.0), ('g3', 64, 9, 2.0, 20.0)]]
driver = '''# 5090：產生器第一輪網格，兩組一批依序跑，各自寫 runs/synth_keep/aicup_synth/gan2f/<cfg>/。每批完成寫 DONE_BATCH<k>，全部完成寫 DONE_GRID1。
import json, pathlib, subprocess, sys, time
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / 'gan2f'
A.mkdir(parents=True, exist_ok=True)
GRID = json.loads(__GRID__)
rc = {}
for k, batch in enumerate(GRID, 1):
    ps = []
    for name, ngf, nb, ln, ll in batch:
        lf = open(A / (name + '.stdout.log'), 'w', encoding='utf-8')
        ps.append((name, subprocess.Popen([sys.executable, '-B', '-X', 'utf8', str(REL / 'gan_refine_2f.py'), '--cfg', name, '--ngf', str(ngf), '--nb', str(nb),
                                           '--lam-nce', str(ln), '--lam-low', str(ll), '--iters', '30000'], stdout=lf, stderr=subprocess.STDOUT), lf))
        time.sleep(20)
    for name, p, lf in ps:
        rc[name] = p.wait(); lf.close()
    (A / ('DONE_BATCH%d' % k)).write_text(json.dumps(rc), encoding='utf-8')
(A / 'DONE_GRID1').write_text(json.dumps(rc), encoding='utf-8')
'''.replace('__GRID__', repr(json.dumps(GRID)))
job = ("# job_gan_grid.ps1 - seg0 adversarial refiner grid (4 configs in parallel). ASCII only.\r\n"
       "$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\\py311\\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }\r\n"
       "$env:PYTHONIOENCODING = 'utf-8'\r\n"
       "$env:HF_HOME = Join-Path $Root 'cache\\hf'\r\n"
       '& "$Root\\envs\\py311\\python.exe" -B -X utf8 "$Root\\code_releases\\hardneg-fb291de\\gan_grid_driver.py"\r\n')
files = {'gan_refine_2f.py': (W / 'tools/seg0_blob/gan_refine_2f.py').read_bytes(), 'seg0_frames.json': json.dumps(seg0).encode('utf-8'),
         'gan_grid_driver.py': driver.encode('utf-8'), 'job_gan_grid.ps1': job.encode('ascii')}
deploy = '''# 經 stdin 送到 5090：部署產生器第一輪網格（已存在就拒絕；確認沒有別的 gan_refine 在跑），用 wmi_start.ps1 啟動。
import base64, json, pathlib, subprocess, sys
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / 'gan2f'
FILES = json.loads(r"""__FILES__""")
for n in ('g1', 'g2', 'g3', 'g4'):
    if (A / n / 'DONE').exists():
        raise SystemExit('exists: ' + n)
PS = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -and $_.CommandLine -like '*gan_refine*' } | Select-Object ProcessId | ConvertTo-Json -Compress")
r = subprocess.run(['powershell', '-NoProfile', '-Command', PS], capture_output=True, timeout=90).stdout.decode('utf-8', 'replace').strip()
if r:
    raise SystemExit('gan_refine already running: ' + r)
for n, b in FILES.items():
    (REL / n).write_bytes(base64.b64decode(b)); print('wrote', n, (REL / n).stat().st_size)
A.mkdir(parents=True, exist_ok=True)
r = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(REL / 'wmi_start.ps1'), '-Script', str(REL / 'job_gan_grid.ps1'), '-Log', str(A / 'grid_job.log')], capture_output=True)
print('start rc', r.returncode, r.stdout.decode('utf-8', 'replace').strip()[-200:], r.stderr.decode('utf-8', 'replace').strip()[-300:])
'''.replace('__FILES__', json.dumps({k: base64.b64encode(v).decode() for k, v in files.items()}))
(J / 'gan_refine_deploy_remote.py').write_text(deploy, encoding='utf-8')
print('ok', {k: len(v) for k, v in files.items()})
