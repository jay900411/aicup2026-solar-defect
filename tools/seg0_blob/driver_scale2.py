# 往上加量（11/29 登記，見 experiments.md「登記（看結果前）：往上加量——臂 4x」）：一支驅動跑完整個佇列。
#   臂 4x：merged4x_native／merged4x_s61（2gsxb 清單＋b1–b3 不重複合成，合成列帶 w＝取樣權重 1/4），種子 0–5；輪數依折對齊 2gsxb 的步數（G03 8、G02 6、G04 8、全資料 8）。
#   對照 2gsxb 種子 3–5：原清單、12 輪（同 driver_arm2gxb.py 的參數），輸出另放 arm2b_2gsxbc（不動 arm2b_2gsxb 的種子 0–2）。
# 順序：G04（4x 種子 0–5、對照 3–5）→ G03 → G02 → 4x 全資料種子 0–2（打段 0 v5c 切片）。
# 開跑前先用 train_cls 自己的函式（load_manifest、split_rows、apply_row_weights）算每臂每折四個部分的取樣總量與步數，
# 4x 與 2gsxb 同折同部分差 >0.5% 就停（寫 FAILED_SCALE2）。第一個 4x 訓練跑完後讀它的紀錄：帶 w 的列數要等於合成列 40,254、w 總和要等於
# 8×合成熱點取樣量＋合成負例取樣量，不符就停。每個訓練的 train= 列數與步數記在 scale2_steps.json。
import json, math, pathlib, re, subprocess, sys, time
import numpy as np
ROOT = pathlib.Path(sys.executable).parents[2]
REL = pathlib.Path(__file__).resolve().parent
PY = sys.executable
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
G = ROOT / 'data/supplement/SolarDefectDataset_supplement/train_groups.csv'
SPLIT = ROOT / 'data/derived/split_by_flight.json'
TEST = ROOT / 'runs/submit/v5c/crops_ir'
S61B = A / 'simhe_s61b'
ARMS = {'4x': {'crops': A / 'merged4x_native', 'sim': A / 'merged4x_s61', 'out': A / 'arm2b_4x', 'epochs': {'4': 8, '3': 8, '2': 6, 'all': 8}},
        '2gsxb': {'crops': A / 'merged2gsx_native', 'sim': A / 'merged2gsxb_s61', 'out': A / 'arm2b_2gsxbc', 'epochs': {'4': 12, '3': 12, '2': 12, 'all': 12}}}
TASKS = []
for f in ('4', '3', '2'):
    TASKS += [('4x', f, s) for s in range(6)] + [('2gsxb', f, s) for s in (3, 4, 5)]
TASKS += [('4x', 'all', s) for s in range(3)]
FAIL = A / 'FAILED_SCALE2'


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def fail(msg):
    FAIL.write_text(msg, encoding='utf-8'); log('FAILED', msg); sys.exit(1)


for arm in ARMS.values():
    arm['out'].mkdir(parents=True, exist_ok=True)
if FAIL.exists():
    fail('previous FAILED_SCALE2 exists; remove it after checking')
# ── 開跑前檢查：用 train_cls 的函式算取樣總量 ──
sys.path.insert(0, str(REL / 'src'))
from spkit.train_cls import load_manifest, split_rows, apply_row_weights, CLASSES  # noqa: E402
pre = {}
for name, arm in ARMS.items():
    rows = load_manifest(str(arm['crops'] / 'manifest_IR.csv'))
    for f in ('4', '3', '2', 'all'):
        tr, _ = split_rows(rows, str(G), 'A' if f == 'all' else f, 'group' if f == 'all' else 'json', f == 'all', None if f == 'all' else str(SPLIT))
        ytr = np.array([CLASSES.index(r['label']) for r in tr])
        sw = apply_row_weights(np.where(ytr == 0, 1.0, 8.0), ytr, tr, [1.0, 8.0, 8.0])
        syn = np.array([r.get('group') == 'EXT' and r['key'].startswith('synth') for r in tr])
        hot = ytr != 0
        m = {'real_neg': float(sw[~syn & ~hot].sum()), 'real_hot': float(sw[~syn & hot].sum()), 'syn_neg': float(sw[syn & ~hot].sum()), 'syn_hot': float(sw[syn & hot].sum())}
        pre[f'{name}|{f}'] = {'train_rows': len(tr), 'steps': (len(tr) // 128) * arm['epochs'][f], 'mass': {k: round(v, 1) for k, v in m.items()},
                              'n_w': sum(r.get('w') not in (None, '') for r in tr), 'w_sum': round(sum(float(r['w']) for r in tr if r.get('w') not in (None, '')), 1)}
bad = []
for f in ('4', '3', '2', 'all'):
    a, b = pre[f'4x|{f}'], pre[f'2gsxb|{f}']
    for k in a['mass']:
        if abs(a['mass'][k] - b['mass'][k]) > 0.005 * max(b['mass'][k], 1.0):
            bad.append(f'{f}:{k} {a["mass"][k]} vs {b["mass"][k]}')
    if abs(a['steps'] - b['steps']) > 0.035 * b['steps']:
        bad.append(f'{f}: steps {a["steps"]} vs {b["steps"]}')
(A / 'scale2_preflight.json').write_text(json.dumps(pre, ensure_ascii=False, indent=1), encoding='utf-8')
if bad:
    fail('preflight: ' + '; '.join(bad))
log('preflight ok', json.dumps({k: (v['train_rows'], v['steps']) for k, v in pre.items()}))
steps_path = A / 'scale2_steps.json'
steps = json.loads(steps_path.read_text(encoding='utf-8')) if steps_path.exists() else {}
first_4x_checked = any(k.startswith('4x|') for k in steps)


def train(name, f, s):
    arm = ARMS[name]; tag = f'{"all" if f == "all" else "G" + f}_s{s}'
    d = arm['out'] / f'w_{tag}'
    extra = ['--train-all'] if f == 'all' else ['--protocol', 'json', '--split-json', str(SPLIT), '--fold', f]
    lp = arm['out'] / f'{tag}.train.log'
    with open(lp, 'w', encoding='utf-8') as lf:
        rc = subprocess.run([PY, '-B', '-X', 'utf8', str(REL / 'src/spkit/train_cls.py'), '--crops', str(arm['crops']), '--mod', 'IR', '--groups', str(G),
                             *extra, '--out', str(d), '--epochs', str(arm['epochs'][f]), '--bs', '128', '--no-context', '--seed', str(s),
                             '--ckpt', 'last', '--sim-crops', str(arm['sim']), '--p-sim', '0.5'], stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        fail(f'{name} {tag} train rc={rc}')
    txt = lp.read_text(encoding='utf-8', errors='replace')
    mt = re.search(r'train=(\d+)', txt); mw = re.search(r'清單列權重 w：(\d+) 列帶 w.*?w 總和 ([0-9.]+)', txt)
    rec = {'train_rows': int(mt.group(1)) if mt else None, 'epochs': arm['epochs'][f], 'n_w': int(mw.group(1)) if mw else 0, 'w_sum': float(mw.group(2)) if mw else 0.0}
    rec['steps'] = (rec['train_rows'] // 128) * arm['epochs'][f] if rec['train_rows'] else None
    return d, tag, rec


def score(name, d, crops, out, tag):
    with open(ARMS[name]['out'] / f'{tag}.score.log', 'a', encoding='utf-8') as lf:
        rc = subprocess.run([PY, '-B', '-X', 'utf8', str(REL / 'src/spkit/classify_crops.py'), '--weights', str(d / 'last.pt'),
                             '--crops', str(crops), '--mod', 'IR', '--out', str(out)], stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        fail(f'{name} {tag} score rc={rc}')


for name, f, s in TASKS:
    arm = ARMS[name]; tag = f'{"all" if f == "all" else "G" + f}_s{s}'
    done_file = arm['out'] / (f'arm2b_{tag}_seg0.json' if f == 'all' else f'arm2b_{tag}_s61.json')
    if done_file.exists():
        continue
    log('start', name, tag, 'epochs', arm['epochs'][f])
    t0 = time.time()
    d, tag, rec = train(name, f, s)
    exp = pre[f'{name}|{f}']
    if rec['train_rows'] != exp['train_rows']:
        fail(f'{name} {tag}: train rows {rec["train_rows"]} != preflight {exp["train_rows"]}')
    if name == '4x' and not first_4x_checked:
        want = 8.0 * exp['mass']['syn_hot'] + exp['mass']['syn_neg']
        if rec['n_w'] != exp['n_w'] or abs(rec['w_sum'] - want) > 0.002 * want:
            fail(f'first 4x log w check: n_w {rec["n_w"]} vs {exp["n_w"]}, w_sum {rec["w_sum"]} vs {want:.1f}')
        first_4x_checked = True; log('first 4x w check ok', rec['n_w'], rec['w_sum'], round(want, 1))
    if f == 'all':
        score(name, d, TEST, arm['out'] / f'arm2b_{tag}_seg0.json', tag)
    else:
        score(name, d, S61B, arm['out'] / f'arm2b_{tag}_s61b.json', tag)
        score(name, d, ROOT / 'data/derived/crops_rect_simhe_s61', arm['out'] / f'arm2b_{tag}_s61.json', tag)
    rec['sec'] = round(time.time() - t0)
    steps[f'{name}|{tag}'] = rec
    steps_path.write_text(json.dumps(steps, ensure_ascii=False, indent=1), encoding='utf-8')
    log('done', name, tag, rec)
(A / 'DONE_SCALE2').write_text('ok', encoding='utf-8')
log('all done')
