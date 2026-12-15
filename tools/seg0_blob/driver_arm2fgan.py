# 臂 2fgan（12/01，規格 docs/spec/gan-refiner-seg0.md B4）：和臂 2f（tools/v33a_chain/driver_arm2f.py）只差 --sim-crops——
#   2f 用 merged2f_s61（手調成像），2fgan 用 merged2f_s61gan（對抗式精修後；gan_refine_all_remote.py 產生）。其餘逐字相同：
#   --crops merged2f_native、B 配方（12 輪、bs 128、只看模組、--ckpt last）、--p-sim 0.5；留出 G03、G02、G04 × 種子 0–2，再 --train-all 種子 0–2。
# 差別只在輸出位置與留出評分：輸出放資料碟 runs/synth_keep/aicup_synth/arm2b_2fgan/（不放 C: 暫存）；
#   留出另外多打一份精修後的留出切片 crops_rect_simhe_s61gan（若存在），原本的 s61／c4 照打，才能和 2f 直接比。
# 只能在精修對照圖經目視核可之後才部署（規格：產生器的成品先經目視）。寫 DONE_ARM2B／FAILED_ARM2B。
import pathlib, subprocess, sys, time
ROOT = pathlib.Path(sys.executable).parents[2]
REL = pathlib.Path(__file__).resolve().parent
PY = sys.executable
# 用法：python driver_arm2fgan.py [精修資料夾名 臂名]；預設 merged2f_s61gan 2fgan。
# 12/01 07:56 起第二版用 merged2f_s61ganall 2fganall（全部用精修圖、不改回原圖）；第一版（摻原圖）改名 *_filt 保留。
SIMNAME = sys.argv[1] if len(sys.argv) > 1 else 'merged2f_s61gan'
VAR = sys.argv[2] if len(sys.argv) > 2 else '2fgan'
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
CROPS, SIM = A / 'merged2f_native', A / SIMNAME
OUT = A / f'arm2b_{VAR}'
for p in (CROPS, SIM):
    if not (p / 'crops_IR.npy').exists():
        raise SystemExit('missing ' + str(p))
if not (SIM / 'DONE_REFINE').exists():
    raise SystemExit('refine not done: ' + str(SIM))
OUT.mkdir(parents=True, exist_ok=True)
G = ROOT / 'data/supplement/SolarDefectDataset_supplement/train_groups.csv'
SPLIT = ROOT / 'data/derived/split_by_flight.json'
TEST = ROOT / 'runs/submit/v5c/crops_ir'
HOLD = [c for c in ('s61', 'c4', 's61gan') if (ROOT / f'data/derived/crops_rect_simhe_{c}' / 'crops_IR.npy').exists()]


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


log('crops', CROPS, 'sim', SIM, 'out', OUT, 'holdout eval', HOLD)
# 先跑全資料三種子（段 0 打分是上傳量測要用的），再跑留出（只報、和 2f 比）。
for s in ('0', '1', '2'):
    tag = f'all_s{s}'
    if (OUT / f'arm2b_{tag}_seg0.json').exists():
        continue
    log('start', tag); t0 = time.time()
    d = train(tag, ['--train-all'])
    score(d, TEST, OUT / f'arm2b_{tag}_seg0.json', tag)
    log('done', tag, round(time.time() - t0), 's')
(OUT / 'DONE_ALL3').write_text('ok', encoding='utf-8')
for f in ('3', '2', '4'):
    for s in ('0', '1', '2'):
        tag = f'G{f}_s{s}'
        if (OUT / f'arm2b_{tag}_{HOLD[-1]}.json').exists():
            continue
        log('start', tag); t0 = time.time()
        d = train(tag, ['--protocol', 'json', '--split-json', str(SPLIT), '--fold', f])
        for c in HOLD:
            score(d, ROOT / f'data/derived/crops_rect_simhe_{c}', OUT / f'arm2b_{tag}_{c}.json', tag)
        log('done', tag, round(time.time() - t0), 's')
(OUT / 'DONE_ARM2B').write_text('ok', encoding='utf-8')
log('all done')
