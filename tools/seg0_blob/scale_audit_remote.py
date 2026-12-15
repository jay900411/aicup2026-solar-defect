# 經 stdin 送到 5090（只讀）：往上加量的合成列稽核（11/29）——
# ① 背景多樣性：各來源（2gsxb 底、b1、b2、b3）與累積（底＝1x、＋b1＝2x、＋b1–b3＝4x）的不同 (影格, 模組) 數與不同影格數；
# ② 畫法一致：各型 rel_p95、intra_max 中位數（原路徑與 s61 兩份清單）逐來源比；
# ③ 段 0 尺度切片（加模糊後）的模組內灰階統計（p50、p95−p50、最大−p50）逐型逐來源比；
# ④ 每列各折訓練列數（split_by_flight.json：留出 G03／G02／G04）——三臂（2gsxb、2x、4x）的實際步數。
# 另回傳一張只給自己看的診斷圖（每型：底 4 張、b2 4 張，段 0 尺度加模糊）。
import base64, collections, csv, json, pathlib, re, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
rows, _ = None, None
with open(A / 'merged4x_native' / 'manifest_IR.csv', encoding='utf-8') as f:
    rn = list(csv.DictReader(f))
with open(A / 'merged4x_s61' / 'manifest_IR.csv', encoding='utf-8') as f:
    rs = list(csv.DictReader(f))
xs = np.load(A / 'merged4x_s61' / 'crops_IR.npy', mmap_mode='r')
syn = [i for i, r in enumerate(rn) if r['group'] == 'EXT' and r['key'].startswith('synth')]


def src(r):
    return r['key'].split('/')[0]  # synth, synthb1, synthb2, synthb3


def kind(r):
    return re.sub(r'\d+', '#', r['key'].split('/')[-1])


bg = collections.defaultdict(set); fr = collections.defaultdict(set); cnt = collections.Counter()
for i in syn:
    r = rn[i]; p = r['key'].split('/')
    bg[src(r)].add((p[1], p[2])); fr[src(r)].add(p[1]); cnt[src(r)] += 1
cum = {}
for name, srcs in (('1x', ['synth']), ('2x', ['synth', 'synthb1']), ('4x', ['synth', 'synthb1', 'synthb2', 'synthb3'])):
    b = set().union(*[bg[s] for s in srcs]); f_ = set().union(*[fr[s] for s in srcs])
    cum[name] = {'rows': sum(cnt[s] for s in srcs), 'distinct_frame_module': len(b), 'distinct_frames': len(f_)}
per_src = {s: {'rows': cnt[s], 'distinct_frame_module': len(bg[s]), 'distinct_frames': len(fr[s])} for s in sorted(cnt)}
stats = collections.defaultdict(lambda: collections.defaultdict(list))
for i in syn:
    a, b = rn[i], rs[i]
    k = (kind(a), src(a))
    stats[k]['nat_p95'].append(float(a['rel_p95'])); stats[k]['nat_imax'].append(float(a['intra_max']))
    stats[k]['s61_p95'].append(float(b['rel_p95'])); stats[k]['s61_imax'].append(float(b['intra_max']))
rng = np.random.default_rng(11)
img_stats = collections.defaultdict(lambda: collections.defaultdict(list))
by_k = collections.defaultdict(list)
for i in syn:
    by_k[(kind(rn[i]), src(rn[i]))].append(i)
for k, ids in by_k.items():
    for i in rng.choice(ids, min(300, len(ids)), replace=False):
        g = np.asarray(xs[i, 0]).astype(np.float32); m = g > 8
        v = g[m] if m.any() else g.ravel()
        p50 = float(np.percentile(v, 50))
        img_stats[k]['p50'].append(p50); img_stats[k]['p95_p50'].append(float(np.percentile(v, 95)) - p50); img_stats[k]['max_p50'].append(float(v.max()) - p50)
med = lambda v: round(float(np.median(v)), 2)  # noqa: E731
table = {}
for k in sorted(set(stats) | set(img_stats)):
    table[f'{k[0]}|{k[1]}'] = {**{n: med(v) for n, v in stats[k].items()}, **{'img_' + n: med(v) for n, v in img_stats[k].items()}, 'n': len(stats[k]['nat_p95'])}
# ④ 各折訓練列數
split = json.loads((ROOT / 'data/derived/split_by_flight.json').read_text(encoding='utf-8'))
folds = {}
for f in ('3', '2', '4'):
    vas = {fr_ for fr_, v in split.items() if str(v) == f} if isinstance(split, dict) and not any(isinstance(v, list) for v in split.values()) else None
    folds[f] = None if vas is None else len(vas)
real_by_frame = collections.Counter(r['frame'] for r in rn if not (r['group'] == 'EXT'))
res_folds = {}
if all(v is not None for v in folds.values()):
    for f in ('3', '2', '4'):
        vas = {fr_ for fr_, v in split.items() if str(v) == f}
        n_val = sum(c for fr_, c in real_by_frame.items() if fr_ in vas)
        n_real = sum(real_by_frame.values()); n_tr_real = sum(c for fr_, c in real_by_frame.items() if fr_ not in vas and fr_ in split)
        n_real_nosplit = sum(c for fr_, c in real_by_frame.items() if fr_ not in split)
        res_folds['G0' + f] = {'val_rows': n_val, 'train_real_rows': n_tr_real, 'real_rows_not_in_split': n_real_nosplit}
        for arm, nsyn, ep in (('2gsxb', 10059, 12), ('2x', 20124, 10), ('4x', 40254, 8)):
            ntr = n_tr_real + nsyn
            res_folds['G0' + f][arm] = {'train_rows': ntr, 'steps': (ntr // 128) * ep}
    n_all_real = sum(real_by_frame.values())
    res_folds['all'] = {arm: {'train_rows': n_all_real + nsyn, 'steps': ((n_all_real + nsyn) // 128) * ep} for arm, nsyn, ep in (('2gsxb', 10059, 12), ('2x', 20124, 10), ('4x', 40254, 8))}
else:
    res_folds = {'split_format': str(type(split)), 'sample': str(list(split.items())[:2])[:300]}
# 診斷圖
tiles = []
kinds = sorted({k[0] for k in by_k})
for kd in kinds:
    line = []
    for s in ('synth', 'synthb2'):
        ids = by_k.get((kd, s), [])
        for i in (rng.choice(ids, 4, replace=False) if len(ids) >= 4 else ids):
            t = cv2.resize(np.asarray(xs[i, 0]), (80, 128), interpolation=cv2.INTER_NEAREST)
            t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR); cv2.putText(t, ('B ' if s == 'synth' else 'N ') + kd[:7], (1, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1)
            line += [t, np.full((128, 3, 3), 60, np.uint8)]
    tiles.append(np.concatenate(line, 1))
wmax = max(t.shape[1] for t in tiles)
img = np.concatenate([np.pad(t, ((0, 3), (0, wmax - t.shape[1]), (0, 0))) for t in tiles], 0)
ok, buf = cv2.imencode('.png', img)
print(json.dumps({'per_src': per_src, 'cum': cum, 'table': table, 'folds': res_folds, 'png': base64.b64encode(buf.tobytes()).decode()}, ensure_ascii=False))
