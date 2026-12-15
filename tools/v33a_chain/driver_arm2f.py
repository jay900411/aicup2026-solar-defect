# 臂 2f（11/27 02:16 登記 7080d3c）：VARIANT＝2f（2b-i 合成＋帶框亮格成對（2f 外觀：框內亮暗點、軟頂、光圈））。流程同臂 2b。
# 留出 G03、G02、G04 × 種子 0–2（打 crops_rect_simhe_s61／c4 不捨入分數），再 --train-all 種子 0–2 對段 0（v5c 切片）打分。
# 配方同臂 2（B 配方＋--sim-crops p 0.5、12 輪、--ckpt last）；權重全部留著。全部放 C: 暫存 aicup_synth/arm2b_<var>/；寫 DONE_ARM2B／FAILED_ARM2B。
import pathlib, subprocess, sys, time
ROOT = pathlib.Path(sys.executable).parents[2]
REL = pathlib.Path(__file__).resolve().parent
PY = sys.executable
VAR = sys.argv[1]
assert VAR == '2f', VAR
A = pathlib.Path(__import__('tempfile').gettempdir()) / 'aicup_synth'
CROPS, SIM = A / f'merged{VAR}_native', A / f'merged{VAR}_s61'
OUT = A / f'arm2b_{VAR}'
OUT.mkdir(parents=True, exist_ok=True)
G = ROOT / 'data/supplement/SolarDefectDataset_supplement/train_groups.csv'
SPLIT = ROOT / 'data/derived/split_by_flight.json'
TEST = ROOT / 'runs/submit/v5c/crops_ir'


def log(*a):
    print(time.strftime('%H:%M:%S'), VAR, *a, flush=True)


def train(tag, extra):
    d = OUT / f'w_{tag}'
    with open(OUT / f'{tag}.train.log', 'w', encoding='utf-8') as lf:
        rc = subprocess.run([PY, '-B', '-X', 'utf8', str(REL / 'src/spkit/train_cls.py'), '--crops', str(CROPS), '--mod', 'IR', '--groups', str(G),
                             *extra, '--out', str(d), '--epochs', '12', '--bs', '128', '--no-context', '--seed', tag.split('_s')[-1],
                             '--ckpt', 'last', '--sim-crops', str(SIM), '--p-sim', '0.5'], stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        (OUT / 'FAILED_ARM2B').write_text(f'{tag} train rc={rc}', encoding='utf-8'); sys.exit(1)
    return d


def score(d, crops, out, tag):
    with open(OUT / f'{tag}.score.log', 'a', encoding='utf-8') as lf:
        rc = subprocess.run([PY, '-B', '-X', 'utf8', str(REL / 'src/spkit/classify_crops.py'), '--weights', str(d / 'last.pt'),
                             '--crops', str(crops), '--mod', 'IR', '--out', str(out)], stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        (OUT / 'FAILED_ARM2B').write_text(f'{tag} score rc={rc}', encoding='utf-8'); sys.exit(1)


log('crops', CROPS, 'sim', SIM, 'out', OUT)
for f in ('3', '2', '4'):
    for s in ('0', '1', '2'):
        tag = f'G{f}_s{s}'
        if (OUT / f'arm2b_{tag}_c4.json').exists():
            continue
        log('start', tag)
        t0 = time.time()
        d = train(tag, ['--protocol', 'json', '--split-json', str(SPLIT), '--fold', f])
        for c in ('s61', 'c4'):
            score(d, ROOT / f'data/derived/crops_rect_simhe_{c}', OUT / f'arm2b_{tag}_{c}.json', tag)
        log('done', tag, round(time.time() - t0), 's')
for s in ('0', '1', '2'):
    tag = f'all_s{s}'
    if (OUT / f'arm2b_{tag}_seg0.json').exists():
        continue
    log('start', tag)
    t0 = time.time()
    d = train(tag, ['--train-all'])
    score(d, TEST, OUT / f'arm2b_{tag}_seg0.json', tag)
    log('done', tag, round(time.time() - t0), 's')
(OUT / 'DONE_ARM2B').write_text('ok', encoding='utf-8')
log('all done')
