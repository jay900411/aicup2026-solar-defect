# 本機（11/29 晚，臂 v2 第二次部署）：第一次合併對不上 2,569 列——2gsxb 的圓團／細長反光／方格熱點三型來自 2b-i 基本合成
# （tools/v33a_chain/synth_2b_remote.py 前半段：同種子 20261126，圓團 σ 封頂 0.67 格），不是 synth_shape_remote.py。
# 這次：把 2b-i 前半段改成新版成像（render 換 img_v2、emit 的段 0 框內縮），產生 v2tmp_shape2b；合併改用它。
# 長條、方塊（v2tmp_st、v2tmp_sq2，6,000 列雜湊全部對上）與真實列（s61v2_real）沿用第一次的產出，不重跑。
import ast, base64, json, pathlib
J = pathlib.Path(__file__).resolve().parent  # repo 版：img_v2_lib.py、prep_v2_pipeline.py 和本檔同資料夾；_v2_merge.py 由 prep_v2_pipeline.py 產生
W = pathlib.Path(__file__).resolve().parents[2]
ACCT = '<HOST_ACCOUNT>'
LIB = (J / 'img_v2_lib.py').read_text(encoding='utf-8')
LIB_CODE = 'GRAD, SATP, PNOISE, SHRINK' + LIB.split('GRAD, SATP, PNOISE, SHRINK', 1)[1]


def one(s, a, b, tag):
    assert s.count(a) == 1, (tag, a[:70], s.count(a))
    return s.replace(a, b)


s = (W / 'tools/v33a_chain/synth_2b_remote.py').read_text(encoding='utf-8')
s = one(s, "OUT = pathlib.Path(tempfile.gettempdir()) / 'aicup_synth'\n", "OUT = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / 'v2tmp_shape2b'\n", 'out')
s = one(s, "lut = IronbowLUT.load(str(ROOT / 'data/derived/ironbow_lut.json'), fast=True); lut.mode = 'nearest'\n",
        "lut = IronbowLUT.load(str(ROOT / 'data/derived/ironbow_lut.json'), fast=True); lut.mode = 'nearest'\n" + LIB_CODE + "\n_rng_img = random.Random(779)\n", 'lib')
s = one(s, "    return quads, G1.shape[1] / G.shape[1], G1.shape[0] / G.shape[0], lut.to_gray(render_he_pseudocolor(G1, lut.palette, 95, 4))\n",
        "    return quads, G1.shape[1] / G.shape[1], G1.shape[0] / G.shape[0], lut.to_gray(render_he_pseudocolor(G1, lut.palette, 95, 4))\n\n\n"
        "def render(G, objs):  # 新版成像（覆蓋上面的 render）\n"
        "    quads = [box(o) for o in objs]\n"
        "    G61, sx, sy = img_v2(G, quads, _rng_img)\n"
        "    return quads, sx, sy, G61\n", 'render')
s = one(s, "    q1 = q * np.array([sx, sy], np.float32)\n    nat[i, 0] = warp_module(G, q, 80, 128)",
        "    q1 = shrink_q(q * np.array([sx, sy], np.float32))  # 新版：段 0 那份的框往內縮\n    nat[i, 0] = warp_module(G, q, 80, 128)", 'emit')
cut = s.index('# 成對合成')
s = s[:cut] + r'''import csv as _csv
def _save_rows(path, rows):
    fields = ['idx', 'key', 'frame', 'group', 'obj', 'label', 'cat', 'eo_crack_count', 'rel_mean', 'rel_p95', 'intra_max', 'quad']
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = _csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, '') for c in fields})
_save_rows(OUT / 'manifest_native.csv', rnB[:nB]); _save_rows(OUT / 'manifest_s61.csv', r6B[:nB])
(OUT / 'DONE').write_text('ok', encoding='utf-8')
print('V2GEN ' + json.dumps({'gen': 'shape2b', 'n': nB, 'sec': round(time.time() - t0)}), flush=True)
'''
ast.parse(s)
assert ACCT not in s
SHAPE2B = s
MERGE = (J / '_v2_merge.py').read_text(encoding='utf-8')
MERGE = one(MERGE, "for gen, fn, fs in (('shape', 'synth_native.npy', 'synth_s61.npy'),", "for gen, fn, fs in (('shape2b', 'synth2b_base_native.npy', 'synth2b_base_s61.npy'),", 'merge-gen')
MERGE = MERGE.replace("# 臂 v2 ③：", "# 臂 v2 ③（第二次：圓團／細長反光／方格熱點三型改用 2b-i 基本合成 v2tmp_shape2b）：")
ast.parse(MERGE)
drv = (J / 'prep_v2_pipeline.py').read_text(encoding='utf-8').split("DRIVER = r'''", 1)[1].split("'''", 1)[0]
drv = one(drv, "for name in ('real', 'shape', 'st', 'sq2', 'merge'):\n    run(name)\n",
          "_f = A / 'FAILED_V2PIPE'\n"
          "if _f.exists() and _f.read_text(encoding='utf-8').startswith('merge rc=1'):\n"
          "    _f.unlink(); log('removed old FAILED_V2PIPE (first merge)')\n"
          "for name in ('shape2b', 'merge'):\n    run(name)\n", 'driver-steps')
drv = drv.replace("LOG = open(A / 'v2pipe.log', 'a', encoding='utf-8')", "LOG = open(A / 'v2pipe.log', 'a', encoding='utf-8')  # 第二次部署（同一份紀錄）")
progs = {'shape2b': SHAPE2B, 'merge': MERGE}
drv = drv.replace('__PROGS__', base64.b64encode(json.dumps(progs).encode('utf-8')).decode())
ast.parse(drv)
assert ACCT not in drv
job = ('# job_v2pipe2.ps1 - arm v2 (second deploy): 2b-i base synthesis with calibrated imaging, merge, train. ASCII only.\r\n'
       # repo 版：根目錄先讀 SP_ROOT，沒設就往上找 envs\py311\python.exe（同 prep_2r4_deploy.py）。實際部署那次用的是寫死的根目錄，只留在本機 job 暫存，邏輯相同。
       "$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\\py311\\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }\r\n"
       "$env:PYTHONIOENCODING = 'utf-8'\r\n"
       '& "$Root\\envs\\py311\\python.exe" -B -X utf8 "$Root\\code_releases\\hardneg-fb291de\\v2pipe2_driver.py"\r\n')
deploy = '''# 經 stdin 送到 5090：部署臂 v2 第二次（已存在就拒絕；確認第一次的真實列、長條、方塊產出都在、沒有別的訓練在跑），用 wmi_start.ps1 啟動。
import base64, json, pathlib, subprocess, sys
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
FILES = json.loads(r"""__FILES__""")
for n in FILES:
    if (REL / n).exists():
        raise SystemExit('exists: ' + n)
for d in ('s61v2_real', 'v2tmp_st', 'v2tmp_sq2'):
    if not (A / d / 'DONE').exists():
        raise SystemExit('missing: ' + d)
for d in ('v2tmp_shape2b', 'merged2v2_s61', 'arm2b_v2'):
    if (A / d).exists():
        raise SystemExit('exists: ' + d)
PS = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -and ($_.CommandLine -like '*train_cls*' -or $_.CommandLine -like '*v2pipe*') } | Select-Object ProcessId | ConvertTo-Json -Compress")
r = subprocess.run(['powershell', '-NoProfile', '-Command', PS], capture_output=True, timeout=90).stdout.decode('utf-8', 'replace').strip()
if r:
    raise SystemExit('already running: ' + r)
for n, b in FILES.items():
    (REL / n).write_bytes(base64.b64decode(b)); print('wrote', n, (REL / n).stat().st_size)
r = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(REL / 'wmi_start.ps1'), '-Script', str(REL / 'job_v2pipe2.ps1'), '-Log', str(A / 'v2pipe2_job.log')], capture_output=True)
print('start rc', r.returncode, r.stdout.decode('utf-8', 'replace').strip()[-200:], r.stderr.decode('utf-8', 'replace').strip()[-300:])
'''.replace('__FILES__', json.dumps({'v2pipe2_driver.py': base64.b64encode(drv.encode('utf-8')).decode(), 'job_v2pipe2.ps1': base64.b64encode(job.encode('ascii')).decode()}))
ast.parse(deploy)
(J / 'v2pipe2_deploy_remote.py').write_text(deploy, encoding='utf-8')
(J / '_v2_shape2b.py').write_text(SHAPE2B, encoding='utf-8'); (J / '_v2_merge2.py').write_text(MERGE, encoding='utf-8')
print('ok', {k: len(v) for k, v in progs.items()})
