# 本機：組臂 v3 的完整背景工作（經 stdin 送 5090 部署、用 wmi_start.ps1 啟動）。
# v3＝v2 只改「段 0 尺度那份」的兩件事：①成像不做色度降採樣（v2 是 1/4，把小亮點的顏色沖淡、反查回灰階就不亮）；
#   ②每型亮點強度乘倍數（原解析度那份不變、亂數不變），讓正例和負例在段 0 尺度的亮度都落進段 0 旗標的範圍（旗標 74／94／117 階）。
# 因為成像改了，真實訓練列的段 0 那份也用同樣成像重切（s61v3_real），免得模型學「模擬比較銳利」。
# 流程：①真實列重切＋三支合成（並行）②合併 merged2v3_s61（真實列依 key＋obj、合成列依原尺寸切片雜湊）＋留出模擬（不同種子，並行）
#       ③像不像（只記錄）④訓練全資料種子 0–2（配方同 v2），打段 0 旗標與留出模擬。
import ast, base64, importlib.util, json, pathlib
J = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('b3', J / 'build_v3_dry.py'); b3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b3)
AMPK = {'neg_blob': 2.5, 'neg_streak': 2.0, 'neg_st': 2.2, 'neg_sq2': 2.0, 'pos_cells': 2.0, 'pos_sq2': 1.2, 'pos_st': 1.0, 'pos_substring': 2.0}
CH = "col = chroma_down_bgr(col, 4)\n"


def gen(g, out, size, hold=False):
    s = b3.v3(g, AMPK, out, size)
    s = b3.one(s, CH, 'col = chroma_down_bgr(col, 1)  # v3：段 0 成像不做色度降採樣\n', 'chroma')
    if hold:
        if g == 'shape2b':
            s = b3.one(s, 'rng = random.Random(20261126)\n', 'rng = random.Random(20261226)  # 留出：不同種子\n', 'seed')
            s = b3.one(s, '_rng_img = random.Random(779)\n', '_rng_img = random.Random(879)\n', 'imgseed')
        elif g == 'st':
            s = b3.one(s, "    rng = random.Random(20261130 if VARIANT == 'st' else 20261131)\n", "    rng = random.Random(20261230)  # 留出：不同種子\n", 'seed')
            s = b3.one(s, '_rng_img = random.Random(777)\n', '_rng_img = random.Random(877)\n', 'imgseed')
        else:
            s = b3.one(s, "    rng = random.Random({'st': 20261130, 'sq': 20261131, 'sp': 20261132, 'sq2': 20261134}[VARIANT])\n", "    rng = random.Random(20261234)  # 留出：不同種子\n", 'seed')
            s = b3.one(s, '_rng_img = random.Random(777)\n', '_rng_img = random.Random(877)\n', 'imgseed')
    ast.parse(s)
    return s


real = (J / '_v2_real.py').read_text(encoding='utf-8')
real = b3.one(real, CH, 'col = chroma_down_bgr(col, 1)  # v3\n', 'real-chroma')
real = b3.one(real, "OUT = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / 's61v2_real'\n", "OUT = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / 's61v3_real'\n", 'real-out')
real = real.replace("print('V2REAL", "print('V3REAL")
merge = (J / '_v2_merge2.py').read_text(encoding='utf-8')
for a, b, n in (("v2tmp_", "v3tmp_", 2), ("'s61v2_real'", "'s61v3_real'", 2), ("merged2v2_s61", "merged2v3_s61", 5), ('V2MERGE', 'V3MERGE', 4)):
    assert merge.count(a) == n, (a, merge.count(a)); merge = merge.replace(a, b)
progs = {'real': real, 'shape2b': gen('shape2b', 'v3tmp_shape2b', 1500), 'st': gen('st', 'v3tmp_st', '1500 * 2'), 'sq2': gen('sq2', 'v3tmp_sq2', '1500 * 2'),
         'merge': merge, 'hold_shape2b': gen('shape2b', 'v3hold_shape2b', 150, True), 'hold_st': gen('st', 'v3hold_st', 600, True), 'hold_sq2': gen('sq2', 'v3hold_sq2', 600, True)}
t = (J / 'hot_profile_tmpl.py').read_text(encoding='utf-8')
PROF = 'def prof(c):' + t.split('def prof(c):')[1].split("out = {'flags'")[0]
src = (J / 'seg0_flags_arm_run_d.py').read_text(encoding='utf-8')
FLAGS = json.loads(src.split('FLAGS = json.loads(r"""')[1].split('""")')[0])
W = pathlib.Path(__file__).resolve().parents[2]
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
SEG0 = sorted({pathlib.Path(f).stem for s in segs if s['seg'] == 0 for f in s['frames']})
REALISM = r'''# 臂 v3 ③ 像不像（只記錄，不擋流程）：13 個亮點特徵，5 折邏輯迴歸 AUC（純 numpy）。
#   a 段 0 旗標 1,052 個 對 v3 全部合成（每型隨機 300）；b 段 0 沒旗標板子 1,500 對 s61v3_real 正常列 1,500（v2 時是 0.757）。
import csv, json, pathlib, random, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
FLAGS = set(json.loads(r"""__FLAGS__""")); SEG0 = set(json.loads(r"""__SEG0__"""))
''' + PROF + r'''
FE = ['p50', 'spread', 'sat', 'tex', 'peak', 'area', 'comp', 'elong', 'x', 'y', 'edge', 'ring', 'dark']
def feats(arr, ids):
    out = []
    for i in ids:
        p = prof(arr[i, 0])
        if p is not None:
            out.append([p[f] for f in FE])
    return np.array(out, np.float64)
def auc(s, y):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def cv_auc(X1, X0, seed=0):
    X = np.vstack([X1, X0]); y = np.r_[np.ones(len(X1)), np.zeros(len(X0))]
    X = np.c_[np.log1p(np.abs(X)) * np.sign(X)]
    rng = np.random.default_rng(seed); f = rng.integers(0, 5, len(y)); s = np.zeros(len(y))
    for k in range(5):
        tr, te = f != k, f == k
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9; Xt = (X[tr] - mu) / sd; Xe = (X[te] - mu) / sd
        w = np.zeros(X.shape[1]); b = 0.0
        for _ in range(400):
            p = 1 / (1 + np.exp(-(Xt @ w + b))); g = p - y[tr]
            w -= 0.1 * (Xt.T @ g / len(g) + 1e-3 * w); b -= 0.1 * g.mean()
        s[te] = Xe @ w + b
    return round(auc(s, y), 3)
rr = random.Random(1129)
rows0 = list(csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8')))
arr0 = np.load(ROOT / 'runs/submit/v5c/crops_ir/crops_IR.npy', mmap_mode='r')
key = lambda r: f"{pathlib.Path(r['key']).stem}|{int(r['obj'])}"
Xf = feats(arr0, [int(r['idx']) for r in rows0 if key(r) in FLAGS])
un = [int(r['idx']) for r in rows0 if pathlib.Path(r['key']).stem in SEG0 and key(r) not in FLAGS]
Xu = feats(arr0, rr.sample(un, 1500))
m = A / 'merged2v3_s61'
rows = list(csv.DictReader(open(m / 'manifest_IR.csv', encoding='utf-8'))); arr = np.load(m / 'crops_IR.npy', mmap_mode='r')
byk = {}
for r in rows:
    if r['group'] == 'EXT':
        byk.setdefault(r['key'].split('/')[-1], []).append(int(r['idx']))
Xs = np.vstack([feats(arr, rr.sample(v, min(300, len(v)))) for v in byk.values()])
nr = [int(r['idx']) for r in rows if r['group'] != 'EXT' and r['label'] == 'solar_panel']
Xn = feats(arr, rr.sample(nr, 1500))
res = {'flags_vs_synth_v3': cv_auc(Xf, Xs), 'unflagged_vs_real_normal_s61v3': cv_auc(Xu, Xn), 'synth_kinds': {k: len(v) for k, v in byk.items()}}
for k, v in byk.items():
    Xk = feats(arr, rr.sample(v, min(300, len(v))))
    res[k] = {f: [round(float(np.percentile(Xk[:, i], q)), 1) for q in (25, 50, 75)] for i, f in enumerate(FE) if f in ('peak', 'area', 'x', 'edge', 'tex')}
(A / 'v3_realism.json').write_text(json.dumps(res, ensure_ascii=False), encoding='utf-8')
print('V3REALISM ' + json.dumps({k: res[k] for k in ('flags_vs_synth_v3', 'unflagged_vs_real_normal_s61v3')}), flush=True)
'''.replace('__FLAGS__', json.dumps(sorted(FLAGS))).replace('__SEG0__', json.dumps(SEG0))
HOLDCROPS = r'''# 臂 v3：把三支留出合成的段 0 尺度切片組成一個切片資料夾 v3hold_crops（給 classify_crops.py 打分）。
import csv, json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
O = A / 'v3hold_crops'; O.mkdir(exist_ok=True)
ARR = {'shape2b': 'synth2b_base', 'st': 'synth2gst_pair', 'sq2': 'synth2gsq2_pair'}
rows_out, parts = [], []
for g in ('shape2b', 'st', 'sq2'):
    d = A / f'v3hold_{g}'
    rs = list(csv.DictReader(open(d / 'manifest_s61.csv', encoding='utf-8'))); a = np.load(d / f'{ARR[g]}_s61.npy', mmap_mode='r')
    for r in rs:
        rr = dict(r); rr['idx'] = str(len(rows_out)); rr['obj'] = '0'; rows_out.append(rr); parts.append(np.asarray(a[int(r['idx'])]))
X = np.stack(parts).astype(np.uint8)
np.save(O / 'crops_IR.npy', X)
with open(O / 'manifest_IR.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys())); w.writeheader(); w.writerows(rows_out)
print('V3HOLD ' + json.dumps({'rows': len(rows_out), 'shape': list(X.shape)}), flush=True)
'''
progs['realism'] = REALISM; progs['holdcrops'] = HOLDCROPS
for k, v in progs.items():
    ast.parse(v)
    assert '<HOST_ACCOUNT>' not in v, k
DRIVER = r'''# 臂 v3 背景工作：①真實列重切＋三支合成（並行）②合併＋留出模擬（並行）③像不像（背景，只記錄）④訓練全資料種子 0–2，打段 0 旗標與留出模擬。
import base64, json, pathlib, subprocess, sys, time
ROOT = pathlib.Path(sys.executable).parents[2]
REL = pathlib.Path(__file__).resolve().parent
PY = sys.executable
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
LOG = open(A / 'v3pipe.log', 'a', encoding='utf-8')
PROGS = json.loads(base64.b64decode(r"""__PROGS__""").decode('utf-8'))


def log(*a):
    LOG.write(time.strftime('%H:%M:%S') + ' ' + ' '.join(str(x) for x in a) + '\n'); LOG.flush()


def start(name):
    p = A / f'_v3_{name}.py'; p.write_text(PROGS[name], encoding='utf-8'); log('start', name)
    return name, subprocess.Popen([PY, '-B', '-X', 'utf8', str(p)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def wait(ps, fatal=True):
    for name, pr in ps:
        out = pr.communicate()[0].decode('utf-8', 'replace').strip().splitlines()
        log('done', name, 'rc', pr.returncode, (out[-1][:300] if out else ''))
        if pr.returncode != 0 and fatal:
            (A / 'FAILED_V3PIPE').write_text(f'{name} rc={pr.returncode}', encoding='utf-8'); sys.exit(1)


wait([start(n) for n in ('real', 'shape2b', 'st', 'sq2')])
wait([start(n) for n in ('merge', 'hold_shape2b', 'hold_st', 'hold_sq2')])
if not (A / 'DONE_V3MERGE').exists():
    (A / 'FAILED_V3PIPE').write_text('merge not done', encoding='utf-8'); sys.exit(1)
wait([start('holdcrops')])
bg = [start('realism')]
CROPS, SIM = A / 'merged2gsx_native', A / 'merged2v3_s61'
OUTD = A / 'arm2b_v3'; OUTD.mkdir(exist_ok=True)
G = ROOT / 'data/supplement/SolarDefectDataset_supplement/train_groups.csv'
TEST = ROOT / 'runs/submit/v5c/crops_ir'
HOLD = A / 'v3hold_crops'


def train(tag, extra):
    d = OUTD / f'w_{tag}'
    with open(OUTD / f'{tag}.train.log', 'w', encoding='utf-8') as lf:
        rc = subprocess.run([PY, '-B', '-X', 'utf8', str(REL / 'src/spkit/train_cls.py'), '--crops', str(CROPS), '--mod', 'IR', '--groups', str(G),
                             *extra, '--out', str(d), '--epochs', '12', '--bs', '128', '--no-context', '--seed', tag.split('_s')[-1],
                             '--ckpt', 'last', '--sim-crops', str(SIM), '--p-sim', '0.5'], stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        (A / 'FAILED_V3PIPE').write_text(f'{tag} train rc={rc}', encoding='utf-8'); sys.exit(1)
    return d


def score(d, crops, out, tag):
    with open(OUTD / f'{tag}.score.log', 'a', encoding='utf-8') as lf:
        rc = subprocess.run([PY, '-B', '-X', 'utf8', str(REL / 'src/spkit/classify_crops.py'), '--weights', str(d / 'last.pt'),
                             '--crops', str(crops), '--mod', 'IR', '--out', str(out)], stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        (A / 'FAILED_V3PIPE').write_text(f'{tag} score rc={rc}', encoding='utf-8'); sys.exit(1)


for s in ('0', '1', '2'):
    tag = f'all_s{s}'
    log('start', tag); t0 = time.time()
    d = train(tag, ['--train-all']); score(d, TEST, OUTD / f'arm2b_{tag}_seg0.json', tag); score(d, HOLD, OUTD / f'arm2b_{tag}_hold.json', tag)
    log('done', tag, round(time.time() - t0), 's')
wait(bg, fatal=False)
(A / 'DONE_V3ALL').write_text('ok', encoding='utf-8')
log('all done')
'''
drv = DRIVER.replace('__PROGS__', base64.b64encode(json.dumps(progs).encode('utf-8')).decode())
ast.parse(drv)
job = ('# job_v3pipe.ps1 - arm v3: seg-0 imaging without chroma subsampling + per-kind spot gain on the seg-0 copy, regenerate, merge, train. ASCII only.\r\n'
       "$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\\py311\\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }\r\n"
       "$env:PYTHONIOENCODING = 'utf-8'\r\n"
       '& "$Root\\envs\\py311\\python.exe" -B -X utf8 "$Root\\code_releases\\hardneg-fb291de\\v3pipe_driver.py"\r\n')
deploy = '''# 經 stdin 送到 5090：部署臂 v3 背景工作（已存在就拒絕；確認沒有別的訓練在跑），用 wmi_start.ps1 啟動。
import base64, json, pathlib, subprocess, sys
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
FILES = json.loads(r"""__FILES__""")
for n in FILES:
    if (REL / n).exists():
        raise SystemExit('exists: ' + n)
for d in ('s61v3_real', 'v3tmp_shape2b', 'v3tmp_st', 'v3tmp_sq2', 'merged2v3_s61', 'arm2b_v3', 'v3hold_shape2b', 'v3hold_st', 'v3hold_sq2', 'v3hold_crops'):
    if (A / d).exists():
        raise SystemExit('exists: ' + d)
PS = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -and $_.CommandLine -like '*train_cls*' } | Select-Object ProcessId | ConvertTo-Json -Compress")
r = subprocess.run(['powershell', '-NoProfile', '-Command', PS], capture_output=True, timeout=90).stdout.decode('utf-8', 'replace').strip()
if r:
    raise SystemExit('train_cls already running: ' + r)
for n, b in FILES.items():
    (REL / n).write_bytes(base64.b64decode(b)); print('wrote', n, (REL / n).stat().st_size)
r = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(REL / 'wmi_start.ps1'), '-Script', str(REL / 'job_v3pipe.ps1'), '-Log', str(A / 'v3pipe_job.log')], capture_output=True)
print('start rc', r.returncode, r.stdout.decode('utf-8', 'replace').strip()[-200:], r.stderr.decode('utf-8', 'replace').strip()[-300:])
'''.replace('__FILES__', json.dumps({'v3pipe_driver.py': base64.b64encode(drv.encode('utf-8')).decode(), 'job_v3pipe.ps1': base64.b64encode(job.encode('ascii')).decode()}))
ast.parse(deploy)
assert '<HOST_ACCOUNT>' not in deploy
(J / 'v3pipe_deploy_remote.py').write_text(deploy, encoding='utf-8')
for k, v in progs.items():
    (J / f'_v3_{k}.py').write_text(v, encoding='utf-8')
print('ok', {k: len(v) for k, v in progs.items()})
