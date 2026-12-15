# 本機（11/29 晚）：新版段 0 成像的整套重做——產生遠端程式並包成一個背景工作（code_releases/hardneg-fb291de/v2pipe_*.py＋job_v2pipe.ps1）。
#   ① build_real_v2：訓練集全部 53,402 列（crops_rect 的列與框）用新成像重切段 0 尺度那份，相對溫度特徵用新影格重算。
#   ② 三支合成產生程式（shape／2g3 st／2g3 sq2）照 2gsxb 的原種子重跑，只換成像（另一個亂數源，不動畫圖案的亂數）→ 熱點實例和 2gsxb 一模一樣。
#   ③ merge_v2：照 merged2gsx_native 的列順序組 merged2v2_s61：真實列依（key, obj）、合成列依原尺寸切片雜湊對回，全部對上才寫。
#   ④ 量像不像（新 s61 的真實正常列 vs 真實段 0 沒旗標，同 8 個量）。
#   ⑤ 訓練：臂 v2＝2gsxb 配方（--crops merged2gsx_native、--sim-crops merged2v2_s61、12 輪、只看模組、p_sim 0.5），先全資料種子 0–2（打段 0），再留出 G04／G03／G02 各種子 0–2。
import ast, base64, json, pathlib
J = pathlib.Path(__file__).resolve().parent
W = pathlib.Path(__file__).resolve().parents[2]
R = W / 'tools/seg0_blob'
ACCT = '<HOST_ACCOUNT>'
LIB = (J / 'img_v2_lib.py').read_text(encoding='utf-8')
LIB_BODY = LIB.split('GRAD, SATP, PNOISE, SHRINK')[0]  # 註解
LIB_CODE = 'GRAD, SATP, PNOISE, SHRINK' + LIB.split('GRAD, SATP, PNOISE, SHRINK', 1)[1]


def one(s, a, b, tag):
    assert s.count(a) == 1, (tag, a[:70], s.count(a))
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
EMIT_V2 = r'''

def emit(nat, s61, rows_nat, rows_61, i, G, G61, q, sx, sy, k, j, kind, frame_prefix):  # 新版：段 0 那份的框往內縮
    q1 = shrink_q(q * np.array([sx, sy], np.float32))
    nat[i, 0] = warp_module(G, q, 80, 128); nat[i, 1] = context_crop(G, q, 80, 128)[0]
    s61[i, 0] = warp_module(G61, q1, 80, 128); s61[i, 1] = context_crop(G61, q1, 80, 128)[0]
    lab = 'hotspot' if kind.startswith('pos') else 'solar_panel'
    for rows, gg, qq in ((rows_nat, G, q), (rows_61, G61, q1)):
        rt, rp_, rm = relative_temperature(gg, qq)
        rows.append({'idx': i, 'key': f'synth/{stem(k)}/{j}/{kind}', 'frame': f'{frame_prefix}{i}', 'group': 'EXT', 'obj': 0, 'label': lab, 'cat': '',
                     'eo_crack_count': 0, 'rel_mean': f'{rt:.2f}', 'rel_p95': f'{rp_:.2f}', 'intra_max': f'{rm:.2f}', 'quad': ''})


_rng_img = random.Random(777)


def render(G, quads):  # 新版成像（覆蓋原本的 render）
    G61, sx, sy = img_v2(G, quads, _rng_img)
    return sx, sy, G61
'''


def g3(variant):
    src = {'st': 'synth_2g3_full_st.py', 'sq2': 'synth_2g3_full_sq2.py'}[variant]
    s = (R / src).read_text(encoding='utf-8')
    s = one(s, "lut = IronbowLUT.load(str(ROOT / 'data/derived/ironbow_lut.json'), fast=True); lut.mode = 'nearest'\n",
            "lut = IronbowLUT.load(str(ROOT / 'data/derived/ironbow_lut.json'), fast=True); lut.mode = 'nearest'\n" + LIB_CODE + '\n', variant + '-lib')
    s = one(s, "    OUT = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'\n",
            f"    OUT = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / 'v2tmp_{variant}'; OUT.mkdir(parents=True, exist_ok=True)\n", variant + '-out')
    marker = {'st': "    if VARIANT == 'sq':\n        paths = {'native': merge2(", 'sq2': "    if VARIANT in ('sq', 'sq2'):\n        paths = {'native': merge2("}[variant]
    a = s.index(marker)
    s = s[:a] + SAVE.replace('\n', '\n    ').rstrip() + '''
    _save_rows(OUT / 'manifest_native.csv', rnP); _save_rows(OUT / 'manifest_s61.csv', r6P)
    (OUT / 'DONE').write_text('ok', encoding='utf-8')
    print('V2GEN ' + json.dumps({'gen': VARIANT, 'n': NP, 'sec': round(time.time() - t0)}), flush=True)
'''
    cut = s.index("if MODE == 'full':")
    s = s[:cut] + EMIT_V2 + '\n\n' + s[cut:]
    ast.parse(s)
    assert ACCT not in s
    return s


def shape():
    s = (R / 'synth_shape_remote.py').read_text(encoding='utf-8')
    s = one(s, "lut = IronbowLUT.load(str(ROOT / 'data/derived/ironbow_lut.json'), fast=True); lut.mode = 'nearest'\n",
            "lut = IronbowLUT.load(str(ROOT / 'data/derived/ironbow_lut.json'), fast=True); lut.mode = 'nearest'\n" + LIB_CODE + "\n_rng_img = random.Random(778)\n", 'shape-lib')
    s = one(s, "OUT = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'\n", "OUT = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / 'v2tmp_shape'\n", 'shape-out')
    old = ("    s = frame_scale(quads, 61.0)\n"
           "    G1 = cv2.resize(G, (max(1, int(round(G.shape[1] * s))), max(1, int(round(G.shape[0] * s)))), interpolation=cv2.INTER_AREA) if s < 1.0 else G\n"
           "    sx, sy = G1.shape[1] / G.shape[1], G1.shape[0] / G.shape[0]\n"
           "    G61 = lut.to_gray(render_he_pseudocolor(G1, lut.palette, 95, 4))\n")
    s = one(s, old, "    G61, sx, sy = img_v2(G, quads, _rng_img)\n", 'shape-render')
    s = one(s, "        q = quads[j]; q1 = q * np.array([sx, sy], np.float32)\n", "        q = quads[j]; q1 = shrink_q(q * np.array([sx, sy], np.float32))\n", 'shape-q1')
    cut = s.index('\n\ndef merge(src_dir, syn_arr, syn_rows, name):')
    s = s[:cut] + SAVE + '''
_save_rows(OUT / 'manifest_native.csv', rows_nat[:n_syn]); _save_rows(OUT / 'manifest_s61.csv', rows_61[:n_syn])
(OUT / 'DONE').write_text('ok', encoding='utf-8')
print('V2GEN ' + json.dumps({'gen': 'shape', 'n': n_syn, 'sec': round(time.time() - t0)}), flush=True)
'''
    ast.parse(s)
    assert ACCT not in s
    return s


REAL = r'''# 臂 v2 ①：訓練集全部列（crops_rect 的列與框）用新版段 0 成像重切段 0 尺度那份 → runs/synth_keep/aicup_synth/s61v2_real。
import csv, json, pathlib, random, sys, time, zlib
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
sys.path.insert(0, str(ROOT / 'code_releases' / 'hardneg-fb291de' / 'src'))
from spkit.data.crops import ordered_quad, warp_module, context_crop, frame_scale, relative_temperature
from spkit.data.ironbow import IronbowLUT
from spkit.data.labelme import load_train_gt
t0 = time.time()
lut = IronbowLUT.load(str(ROOT / 'data/derived/ironbow_lut.json'), fast=True); lut.mode = 'nearest'
__LIB__
OUT = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / 's61v2_real'
if (OUT / 'DONE').exists():
    print('V2REAL skip'); sys.exit(0)
OUT.mkdir(parents=True, exist_ok=True)
tr = ROOT / 'data/train/9_16_train_set/train'
gt = load_train_gt(str(tr), modalities=('IR',))
gtn = {pathlib.Path(k).name: k for k in gt}
SRC = ROOT / 'data/derived/crops_rect_simhe_s61'
rows = list(csv.DictReader(open(SRC / 'manifest_IR.csv', encoding='utf-8')))
assert [int(r['idx']) for r in rows] == list(range(len(rows)))
arr = np.lib.format.open_memmap(str(OUT / 'crops_IR.npy'), mode='w+', dtype=np.uint8, shape=(len(rows), 2, 128, 80))
byk = {}
for r in rows:
    byk.setdefault(r['key'], []).append(r)


def box(o):
    return ordered_quad(cv2.boxPoints(cv2.minAreaRect(np.array(o['points'], np.float32))).astype(np.float32))


out_rows = []
done = 0
for k, rs in byk.items():
    name = pathlib.Path(k).name
    G = cv2.imread(str(tr / 'IR' / 'image' / name), cv2.IMREAD_GRAYSCALE)
    quads_gt = [box(o) for o in gt[gtn[name]]]
    rng = random.Random(zlib.crc32(name.encode("utf-8")))  # 固定雜湊（內建 hash 每次執行不同）
    G61, sx, sy = img_v2(G, quads_gt, rng)
    for r in rs:
        q = ordered_quad(np.array([[float(v) for v in p.split(',')] for p in r['quad'].split(';')], np.float32))
        q1 = shrink_q(q * np.array([sx, sy], np.float32))
        i = int(r['idx'])
        arr[i, 0] = warp_module(G61, q1, 80, 128); arr[i, 1] = context_crop(G61, q1, 80, 128)[0]
        rt, rp, rm = relative_temperature(G61, q1)
        rr = dict(r); rr['rel_mean'] = f'{rt:.2f}'; rr['rel_p95'] = f'{rp:.2f}'; rr['intra_max'] = f'{rm:.2f}'
        out_rows.append(rr)
    done += 1
    if done % 100 == 0:
        print('frames', done, len(byk), round(time.time() - t0), 's', file=sys.stderr, flush=True)
arr.flush()
out_rows.sort(key=lambda r: int(r['idx']))
fields = list(rows[0].keys())
with open(OUT / 'manifest_IR.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(out_rows)
(OUT / 'DONE').write_text('ok', encoding='utf-8')
print('V2REAL ' + json.dumps({'rows': len(out_rows), 'frames': len(byk), 'sec': round(time.time() - t0)}), flush=True)
'''.replace('__LIB__', LIB_CODE)

MERGE = r'''# 臂 v2 ③：照 merged2gsx_native 的列順序組 merged2v2_s61（真實列依 key＋obj、合成列依原尺寸切片雜湊），全部對上才寫；④ 量像不像。
import csv, hashlib, json, pathlib, random, re, sys, time
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
t0 = time.time()
OUT = A / 'merged2v2_s61'
if (OUT / 'crops_IR.npy').exists():
    raise SystemExit('exists: merged2v2_s61')
base_rows = list(csv.DictReader(open(A / 'merged2gsx_native' / 'manifest_IR.csv', encoding='utf-8')))
base_arr = np.load(A / 'merged2gsx_native' / 'crops_IR.npy', mmap_mode='r')
real_rows = list(csv.DictReader(open(A / 's61v2_real' / 'manifest_IR.csv', encoding='utf-8')))
real_arr = np.load(A / 's61v2_real' / 'crops_IR.npy', mmap_mode='r')
real_ix = {(r['key'], r['obj']): (int(r['idx']), r) for r in real_rows}
hmap = {}
for gen, fn, fs in (('shape', 'synth_native.npy', 'synth_s61.npy'), ('st', 'synth2gst_pair_native.npy', 'synth2gst_pair_s61.npy'), ('sq2', 'synth2gsq2_pair_native.npy', 'synth2gsq2_pair_s61.npy')):
    d = A / f'v2tmp_{gen}'
    rn = list(csv.DictReader(open(d / 'manifest_native.csv', encoding='utf-8'))); rs = list(csv.DictReader(open(d / 'manifest_s61.csv', encoding='utf-8')))
    an = np.load(d / fn, mmap_mode='r'); as_ = np.load(d / fs, mmap_mode='r')
    for a, b in zip(rn, rs):
        i = int(a['idx'])
        hmap.setdefault(hashlib.sha1(np.ascontiguousarray(an[i]).tobytes()).hexdigest(), (gen, i, b, as_))
N = len(base_rows)
out = np.lib.format.open_memmap(str(OUT.parent / 'merged2v2_s61_tmp.npy'), mode='w+', dtype=np.uint8, shape=(N, 2, 128, 80))
rows_out = []; miss = []; nsyn = 0
for r in base_rows:
    i = int(r['idx'])
    if r['group'] == 'EXT':
        h = hashlib.sha1(np.ascontiguousarray(base_arr[i]).tobytes()).hexdigest()
        if h not in hmap:
            miss.append(r['key']); continue
        gen, j, b, as_ = hmap[h]
        out[i] = as_[j]; rr = dict(r); rr['rel_mean'], rr['rel_p95'], rr['intra_max'] = b['rel_mean'], b['rel_p95'], b['intra_max']
        nsyn += 1
    else:
        hit = real_ix.get((r['key'], r['obj']))
        if hit is None:
            miss.append(r['key']); continue
        j, b = hit
        out[i] = real_arr[j]; rr = dict(r); rr['rel_mean'], rr['rel_p95'], rr['intra_max'] = b['rel_mean'], b['rel_p95'], b['intra_max']
    rows_out.append(rr)
if miss:
    print('V2MERGE ' + json.dumps({'ok': False, 'missing': len(miss), 'examples': miss[:5]}), flush=True); sys.exit(1)
out.flush(); del out
OUT.mkdir()
(OUT.parent / 'merged2v2_s61_tmp.npy').rename(OUT / 'crops_IR.npy')
with open(OUT / 'manifest_IR.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(base_rows[0].keys())); w.writeheader(); w.writerows(rows_out)
chk = list(csv.DictReader(open(OUT / 'manifest_IR.csv', encoding='utf-8')))
aligned = len(chk) == N and all(a['key'] == b['key'] and a['obj'] == b['obj'] and a['idx'] == b['idx'] for a, b in zip(chk, base_rows))
print('V2MERGE ' + json.dumps({'ok': aligned, 'rows': N, 'synthetic_mapped': nsyn, 'sec': round(time.time() - t0)}), flush=True)
(A / ('DONE_V2MERGE' if aligned else 'FAILED_V2MERGE')).write_text('ok' if aligned else 'misaligned', encoding='utf-8')
'''

DRIVER = r'''# 臂 v2 背景工作：依序跑 ①真實列重切 ②三支合成 ③合併 ④訓練（全資料種子 0–2 打段 0，再留出 G04／G03／G02 各種子 0–2）。
import base64, json, pathlib, subprocess, sys, time
ROOT = pathlib.Path(sys.executable).parents[2]
REL = pathlib.Path(__file__).resolve().parent
PY = sys.executable
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
LOG = open(A / 'v2pipe.log', 'a', encoding='utf-8')
PROGS = json.loads(base64.b64decode(r"""__PROGS__""").decode('utf-8'))


def log(*a):
    LOG.write(time.strftime('%H:%M:%S') + ' ' + ' '.join(str(x) for x in a) + '\n'); LOG.flush()


def run(name):
    p = A / f'_v2_{name}.py'; p.write_text(PROGS[name], encoding='utf-8')
    log('start', name)
    r = subprocess.run([PY, '-B', '-X', 'utf8', str(p)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tail = r.stdout.decode('utf-8', 'replace').strip().splitlines()[-1:] if r.stdout else ['']
    log('done', name, 'rc', r.returncode, tail[0][:300])
    if r.returncode != 0:
        (A / 'FAILED_V2PIPE').write_text(f'{name} rc={r.returncode}', encoding='utf-8'); sys.exit(1)


for name in ('real', 'shape', 'st', 'sq2', 'merge'):
    run(name)
CROPS, SIM = A / 'merged2gsx_native', A / 'merged2v2_s61'
OUTD = A / 'arm2b_v2'; OUTD.mkdir(exist_ok=True)
G = ROOT / 'data/supplement/SolarDefectDataset_supplement/train_groups.csv'
SPLIT = ROOT / 'data/derived/split_by_flight.json'
TEST = ROOT / 'runs/submit/v5c/crops_ir'
S61B = A / 'simhe_s61b'


def train(tag, extra):
    d = OUTD / f'w_{tag}'
    with open(OUTD / f'{tag}.train.log', 'w', encoding='utf-8') as lf:
        rc = subprocess.run([PY, '-B', '-X', 'utf8', str(REL / 'src/spkit/train_cls.py'), '--crops', str(CROPS), '--mod', 'IR', '--groups', str(G),
                             *extra, '--out', str(d), '--epochs', '12', '--bs', '128', '--no-context', '--seed', tag.split('_s')[-1],
                             '--ckpt', 'last', '--sim-crops', str(SIM), '--p-sim', '0.5'], stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        (A / 'FAILED_V2PIPE').write_text(f'{tag} train rc={rc}', encoding='utf-8'); sys.exit(1)
    return d


def score(d, crops, out, tag):
    with open(OUTD / f'{tag}.score.log', 'a', encoding='utf-8') as lf:
        rc = subprocess.run([PY, '-B', '-X', 'utf8', str(REL / 'src/spkit/classify_crops.py'), '--weights', str(d / 'last.pt'),
                             '--crops', str(crops), '--mod', 'IR', '--out', str(out)], stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        (A / 'FAILED_V2PIPE').write_text(f'{tag} score rc={rc}', encoding='utf-8'); sys.exit(1)


for s in ('0', '1', '2'):
    tag = f'all_s{s}'
    if (OUTD / f'arm2b_{tag}_seg0.json').exists():
        continue
    log('start', tag); t0 = time.time()
    d = train(tag, ['--train-all']); score(d, TEST, OUTD / f'arm2b_{tag}_seg0.json', tag)
    log('done', tag, round(time.time() - t0), 's')
(A / 'DONE_V2ALL').write_text('ok', encoding='utf-8')
for f in ('4', '3', '2'):
    for s in ('0', '1', '2'):
        tag = f'G{f}_s{s}'
        if (OUTD / f'arm2b_{tag}_s61.json').exists():
            continue
        log('start', tag); t0 = time.time()
        d = train(tag, ['--protocol', 'json', '--split-json', str(SPLIT), '--fold', f])
        score(d, S61B, OUTD / f'arm2b_{tag}_s61b.json', tag)
        score(d, ROOT / 'data/derived/crops_rect_simhe_s61', OUTD / f'arm2b_{tag}_s61.json', tag)
        log('done', tag, round(time.time() - t0), 's')
(A / 'DONE_V2PIPE').write_text('ok', encoding='utf-8')
log('all done')
'''

progs = {'real': REAL, 'shape': shape(), 'st': g3('st'), 'sq2': g3('sq2'), 'merge': MERGE}
for k, v in progs.items():
    ast.parse(v)
    assert ACCT not in v, k
drv = DRIVER.replace('__PROGS__', base64.b64encode(json.dumps(progs).encode('utf-8')).decode())
ast.parse(drv)
job = ('# job_v2pipe.ps1 - arm v2: re-render seg-0-scale crops with the calibrated imaging, regenerate 2gsxb synthetics, merge, train. ASCII only.\r\n'
       # repo 版：根目錄先讀 SP_ROOT，沒設就往上找 envs\py311\python.exe（同 prep_2r4_deploy.py）。實際部署那次用的是寫死的根目錄，只留在本機 job 暫存，邏輯相同。
       "$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\\py311\\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }\r\n"
       "$env:PYTHONIOENCODING = 'utf-8'\r\n"
       '& "$Root\\envs\\py311\\python.exe" -B -X utf8 "$Root\\code_releases\\hardneg-fb291de\\v2pipe_driver.py"\r\n')
deploy = '''# 經 stdin 送到 5090：部署臂 v2 背景工作（已存在就拒絕；確認沒有別的訓練在跑），用 wmi_start.ps1 啟動。
import base64, json, pathlib, subprocess, sys
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
FILES = json.loads(r"""__FILES__""")
for n in FILES:
    if (REL / n).exists():
        raise SystemExit('exists: ' + n)
for d in ('s61v2_real', 'v2tmp_shape', 'v2tmp_st', 'v2tmp_sq2', 'merged2v2_s61', 'arm2b_v2'):
    if (A / d).exists():
        raise SystemExit('exists: ' + d)
PS = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -and $_.CommandLine -like '*train_cls*' } | Select-Object ProcessId | ConvertTo-Json -Compress")
r = subprocess.run(['powershell', '-NoProfile', '-Command', PS], capture_output=True, timeout=90).stdout.decode('utf-8', 'replace').strip()
if r:
    raise SystemExit('train_cls already running: ' + r)
for n, b in FILES.items():
    (REL / n).write_bytes(base64.b64decode(b)); print('wrote', n, (REL / n).stat().st_size)
r = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(REL / 'wmi_start.ps1'), '-Script', str(REL / 'job_v2pipe.ps1'), '-Log', str(A / 'v2pipe_job.log')], capture_output=True)
print('start rc', r.returncode, r.stdout.decode('utf-8', 'replace').strip()[-200:], r.stderr.decode('utf-8', 'replace').strip()[-300:])
'''.replace('__FILES__', json.dumps({'v2pipe_driver.py': base64.b64encode(drv.encode('utf-8')).decode(), 'job_v2pipe.ps1': base64.b64encode(job.encode('ascii')).decode()}))
ast.parse(deploy)
(J / 'v2pipe_deploy_remote.py').write_text(deploy, encoding='utf-8')
for k, v in progs.items():
    (J / f'_v2_{k}.py').write_text(v, encoding='utf-8')
print('ok', {k: len(v) for k, v in progs.items()})
