# 本機（11/29 往上加量）：把三支合成程式改成「只產生一批新的不重複樣本」的版本，打包成一個遠端背景工作。
#   synth_shape_remote.py → cells／streak／blob（substring 照 2gsx 的做法不用，合併時再丟）
#   synth_2g3_full_st.py → st 成對；synth_2g3_full_sq2.py → sq2 成對
# 改的只有：輸出位置（D: runs/synth_keep/aicup_synth/batch_<gen>_<tag>）、亂數種子（每批不同）、key 與 frame 前綴加批次標記、
# 不再和舊的底合併（只存這批的陣列＋兩份清單），預覽圖拿掉。畫法、數量、背景影格池都不動。
import ast, base64, json, pathlib
J = pathlib.Path(__file__).resolve().parent  # repo 版：三支合成產生程式和本檔同一個資料夾
ACCT = '<HOST_ACCOUNT>'
BATCHES = [('b1', 20261201), ('b2', 20261202), ('b3', 20261203)]


def must(s, a, b):
    assert s.count(a) == 1, (a[:80], s.count(a))
    return s.replace(a, b)


SAVE = r'''
import csv as _csv
def _save_rows(path, rows):
    fields = ['idx', 'key', 'frame', 'group', 'obj', 'label', 'cat', 'eo_crack_count', 'rel_mean', 'rel_p95', 'intra_max', 'quad']
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = _csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, '') for c in fields})
'''


def shape(tag, seed):
    s = (J / 'synth_shape_remote.py').read_text(encoding='utf-8')
    s = must(s, 'rng = random.Random(20261126); nrng = np.random.default_rng(20261126)', f'rng = random.Random({seed}); nrng = np.random.default_rng({seed})')
    s = must(s, "OUT = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'\n", f"OUT = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / 'batch_shape_{tag}'\n")
    s = must(s, "rows.append({'idx': i, 'key': f'synth/{stem(k)}/{j}/{kind}', 'frame': f'synth_{i}',",
             f"rows.append({{'idx': i, 'key': f'synth{tag}/{{stem(k)}}/{{j}}/{{kind}}', 'frame': f'synth{tag}_{{i}}',")
    cut = s.index('\n\ndef merge(src_dir, syn_arr, syn_rows, name):')
    s = s[:cut] + SAVE + f'''
_save_rows(OUT / 'manifest_native.csv', rows_nat[:n_syn]); _save_rows(OUT / 'manifest_s61.csv', rows_61[:n_syn])
(OUT / 'DONE').write_text('ok', encoding='utf-8')
print('BATCH ' + json.dumps({{'gen': 'shape', 'tag': '{tag}', 'seed': {seed}, 'n': n_syn, 'n_pos': sum(1 for r in rows_61[:n_syn] if r['label'] == 'hotspot'), 'sec': round(time.time() - t0)}}), flush=True)
'''
    return s


def g3(variant, tag, seed):
    src = {'st': 'synth_2g3_full_st.py', 'sq2': 'synth_2g3_full_sq2.py'}[variant]
    s = (J / src).read_text(encoding='utf-8')
    s = must(s, "    OUT = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'\n",
             f"    OUT = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / 'batch_{variant}_{tag}'; OUT.mkdir(parents=True, exist_ok=True)\n")
    seed_line = {'st': "    rng = random.Random(20261130 if VARIANT == 'st' else 20261131)",
                 'sq2': "    rng = random.Random({'st': 20261130, 'sq': 20261131, 'sp': 20261132, 'sq2': 20261134}[VARIANT])"}[variant]
    s = must(s, seed_line, f"    rng = random.Random({seed})")
    s = must(s, "rows.append({'idx': i, 'key': f'synth/{stem(k)}/{j}/{kind}', 'frame': f'{frame_prefix}{i}',",
             f"rows.append({{'idx': i, 'key': f'synth{tag}/{{stem(k)}}/{{j}}/{{kind}}', 'frame': f'{{frame_prefix}}{tag}_{{i}}',")
    marker = {'st': "    if VARIANT == 'sq':\n        paths = {'native': merge2(", 'sq2': "    if VARIANT in ('sq', 'sq2'):\n        paths = {'native': merge2("}[variant]
    assert s.count(marker) == 1, variant
    a = s.index(marker)
    s = s[:a] + SAVE.replace('\n', '\n    ').rstrip() + f'''
    _save_rows(OUT / 'manifest_native.csv', rnP); _save_rows(OUT / 'manifest_s61.csv', r6P)
    (OUT / 'DONE').write_text('ok', encoding='utf-8')
    print('BATCH ' + json.dumps({{'gen': VARIANT, 'tag': '{tag}', 'seed': {seed}, 'n': NP, 'modes': modes, 'narrow': narrow, 'sec': round(time.time() - t0)}}), flush=True)
'''
    return s


progs = {}
for tag, seed in BATCHES:
    progs[f'shape_{tag}'] = shape(tag, seed)
    progs[f'st_{tag}'] = g3('st', tag, seed + 100)
    progs[f'sq2_{tag}'] = g3('sq2', tag, seed + 200)
for k, v in progs.items():
    ast.parse(v)
    assert ACCT not in v, k
runner = '''# 遠端背景工作：依序跑 9 支「只產生一批」的合成程式（每支用 py311 跑，stdout/err 進 log），全部跑完寫 DONE_BATCHES。
import base64, json, pathlib, subprocess, sys, time
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
PROGS = json.loads(base64.b64decode(r"""__PROGS__""").decode('utf-8'))
log = open(A / 'batches.log', 'a', encoding='utf-8')
for name, src in PROGS.items():
    out_dir = A / ('batch_' + name)
    if (out_dir / 'DONE').exists():
        log.write(time.strftime('%H:%M:%S') + ' skip ' + name + '\\n'); log.flush(); continue
    p = A / ('_prog_' + name + '.py'); p.write_text(src, encoding='utf-8')
    log.write(time.strftime('%H:%M:%S') + ' start ' + name + '\\n'); log.flush()
    r = subprocess.run([sys.executable, '-B', '-X', 'utf8', str(p)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tail = r.stdout.decode('utf-8', 'replace').strip().splitlines()[-1:] if r.stdout else []
    log.write(time.strftime('%H:%M:%S') + f' done {name} rc={r.returncode} ' + (tail[0][:300] if tail else '') + '\\n'); log.flush()
    if r.returncode != 0:
        (A / 'FAILED_BATCHES').write_text(name + ' rc=' + str(r.returncode), encoding='utf-8'); sys.exit(1)
(A / 'DONE_BATCHES').write_text('ok', encoding='utf-8')
'''.replace('__PROGS__', base64.b64encode(json.dumps(progs).encode('utf-8')).decode())
ast.parse(runner)
job = ('# job_synth_batches.ps1 - 9 synthesis batches (shape/st/sq2 x b1..b3) for the quantity scale-up. ASCII only.\r\n'
       # repo 版：根目錄先讀 SP_ROOT，沒設就往上找 envs\py311\python.exe（同 prep_2r4_deploy.py）。實際部署那次用的是寫死的根目錄，只留在本機 job 暫存，邏輯相同。
       "$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\\py311\\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }\r\n"
       "$env:PYTHONIOENCODING = 'utf-8'\r\n"
       '& "$Root\\envs\\py311\\python.exe" -B -X utf8 "$Root\\code_releases\\hardneg-fb291de\\synth_batches_runner.py"\r\n')
deploy = '''# 經 stdin 送到 5090：部署合成批次的背景工作（runner＋job 檔，已存在就拒絕），確認沒有舊的批次資料夾，再用 wmi_start.ps1 背景啟動。
import base64, json, pathlib, subprocess, sys
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
FILES = json.loads(r"""__FILES__""")
for n in FILES:
    if (REL / n).exists():
        raise SystemExit('exists: ' + n)
old = [p.name for p in A.glob('batch_*')]
if old or (A / 'DONE_BATCHES').exists():
    raise SystemExit('batch dirs exist: ' + ','.join(old))
for n, b in FILES.items():
    (REL / n).write_bytes(base64.b64decode(b)); print('wrote', n, (REL / n).stat().st_size)
r = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(REL / 'wmi_start.ps1'), '-Script', str(REL / 'job_synth_batches.ps1'), '-Log', str(A / 'synth_batches_job.log')], capture_output=True)
print('start rc', r.returncode, r.stdout.decode('utf-8', 'replace').strip()[-200:], r.stderr.decode('utf-8', 'replace').strip()[-300:])
'''.replace('__FILES__', json.dumps({'synth_batches_runner.py': base64.b64encode(runner.encode('utf-8')).decode(), 'job_synth_batches.ps1': base64.b64encode(job.encode('ascii')).decode()}))
ast.parse(deploy)
(J / 'synth_batches_deploy_remote.py').write_text(deploy, encoding='utf-8')
print('ok', len(progs), 'programs;', {k: len(v) for k, v in list(progs.items())[:3]})
