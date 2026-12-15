# 本機：組「臂 2r4」（量的對照：2gsxb 同一份清單，合成列只留 1/4 不重複的實例、每個複製 4 次）的遠端部署程式。
# 列數、熱點比例、×8 抽樣與 ×8 損失、訓練步數都和 2gsxb 相同，只差不重複的合成樣本數（1/4）。
# 驅動程式改自 driver_arm2gxb.py：臂名 2r4、路徑改到 D: 的 runs/synth_keep/aicup_synth、不檢查合成完成標記、不重打其他臂。
import ast, base64, json, pathlib
J = pathlib.Path(__file__).resolve().parent
ACCT = '<HOST_ACCOUNT>'
drv = (J / 'driver_arm2gxb.py').read_text(encoding='utf-8')
rep = [("assert VAR in ('2gsxb',), VAR", "assert VAR in ('2r4',), VAR"),
       ("A = pathlib.Path(r'C:\\Users\\" + ACCT + "\\AppData\\Local\\Temp\\aicup_synth')", "A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'"),
       ("CROPS, SIM = A / 'merged2gsx_native', A / 'merged2gsxb_s61'", "CROPS, SIM = A / 'merged2r4_native', A / 'merged2gsxb_s61'"),
       ("if not (A / f'DONE_SYNTH_{VAR}').exists() or not (CROPS / 'crops_IR.npy').exists() or not (SIM / 'crops_IR.npy').exists():",
        "if not (CROPS / 'crops_IR.npy').exists() or not (SIM / 'crops_IR.npy').exists():")]
for a, b in rep:
    assert drv.count(a) == 1, a
    drv = drv.replace(a, b)
i0 = drv.index('# 對照：既有各臂的留出權重'); i1 = drv.index("(OUT / 'DONE_ARM2B').write_text('ok', encoding='utf-8')")
drv = drv[:i0] + drv[i1:]
drv = ('# 臂 2r4（11/29 02:4x 登記，量的對照）：2gsxb 的清單，合成列只留 1/4 不重複的實例、每個複製 4 次（merged2r4_native），其餘同 2gsxb。改自 driver_arm2gxb.py。\n' + drv)
assert ACCT not in drv
ast.parse(drv)
job = ('# job_arm2r4.ps1 - arm 2r4: 2gsxb manifest with 1/4 unique synthetic instances repeated 4x; train-all x3, LOFO G03/G02/G04 x3. ASCII only.\r\n'
       # repo 版：根目錄先讀 SP_ROOT，沒設就往上找 envs\py311\python.exe（同 scripts/remote/jobs/*.ps1）。實際部署那次用的是寫死的根目錄，只留在本機 job 暫存，邏輯相同。
       "$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\\py311\\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }\r\n"
       "$env:PYTHONIOENCODING = 'utf-8'\r\n"
       '& "$Root\\envs\\py311\\python.exe" -B -X utf8 "$Root\\code_releases\\hardneg-fb291de\\driver_arm2r4.py" 2r4\r\n')
files = {'driver_arm2r4.py': base64.b64encode(drv.encode('utf-8')).decode(), 'job_arm2r4.ps1': base64.b64encode(job.encode('ascii')).decode()}
remote = '''# 經 stdin 送到 5090：組 merged2r4_native（只寫新清單＋硬連結陣列），部署臂 2r4 的驅動程式與 job 檔（已存在就拒絕），確認 GPU 空著，再用 wmi_start.ps1 背景啟動。
import base64, collections, csv, json, os, pathlib, random, re, shutil, subprocess, sys
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
SRC, DST = A / 'merged2gsx_native', A / 'merged2r4_native'
FILES = json.loads(r"""__FILES__""")
for n in FILES:
    if (REL / n).exists():
        raise SystemExit('exists: ' + n)
if DST.exists() or (A / 'arm2b_2r4').exists():
    raise SystemExit('merged2r4_native or arm2b_2r4 exists')
with open(SRC / 'manifest_IR.csv', encoding='utf-8') as f:
    rd = csv.DictReader(f); rows = list(rd); fields = rd.fieldnames
REAL = {'G%02d' % n for n in range(1, 13)}
real = [r for r in rows if r['group'] in REAL]; ext = [r for r in rows if r['group'] not in REAL]
units = collections.OrderedDict()
for r in ext:
    u = (re.sub(r'/(pos|neg)_', '/X_', r['key']), int(r['obj']) // 2)
    units.setdefault(u, []).append(r)
by_sig = collections.defaultdict(list)
for u, rs in units.items():
    by_sig[tuple(sorted(r['label'] for r in rs))].append(u)
rng = random.Random(0); keep = []
for sig in sorted(by_sig):
    us = by_sig[sig][:]; rng.shuffle(us); keep += us[:round(len(us) / 4)]
keep_set = set(keep)
new_ext = [r for rep in range(4) for u in units if u in keep_set for r in units[u]]
out_rows = real + new_ext
info = {'src_rows': len(rows), 'real': len(real), 'ext': len(ext), 'units': len(units), 'kept_units': len(keep), 'new_ext': len(new_ext), 'out_rows': len(out_rows),
        'labels_src': dict(collections.Counter(r['label'] for r in rows)), 'labels_out': dict(collections.Counter(r['label'] for r in out_rows)),
        'unique_ext_idx_src': len({r['idx'] for r in ext}), 'unique_ext_idx_out': len({r['idx'] for r in new_ext}), 'sig': {str(k): len(v) for k, v in by_sig.items()}}
DST.mkdir(parents=True)
with open(DST / 'manifest_IR.csv', 'w', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(out_rows)
try:
    os.link(SRC / 'crops_IR.npy', DST / 'crops_IR.npy'); info['array'] = 'hardlink'
except OSError as e:
    shutil.copy2(SRC / 'crops_IR.npy', DST / 'crops_IR.npy'); info['array'] = 'copy ' + repr(e)[:80]
print(json.dumps(info, ensure_ascii=False))
import torch
free, total = torch.cuda.mem_get_info(); print('gpu free GB', round(free / 1e9, 1), 'of', round(total / 1e9, 1))
if free < 6e9:
    raise SystemExit('GPU 可用顯存不足 6 GB，不開跑')
for n, b in FILES.items():
    (REL / n).write_bytes(base64.b64decode(b)); print('wrote', n, (REL / n).stat().st_size)
r = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(REL / 'wmi_start.ps1'), '-Script', str(REL / 'job_arm2r4.ps1'), '-Log', str(A / 'arm2r4.log')], capture_output=True)
print('start rc', r.returncode, r.stdout.decode('utf-8', 'replace').strip()[-200:], r.stderr.decode('utf-8', 'replace').strip()[-300:])
'''.replace('__FILES__', json.dumps(files))
ast.parse(remote)
(J / 'arm2r4_deploy_remote.py').write_text(remote, encoding='utf-8')
print('ok', {k: len(v) for k, v in files.items()})
