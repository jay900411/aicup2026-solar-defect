# 本機（12/01）：量測檔 v45a——「熱點堆對亮正常堆」小分類器（poolcnn_score.py，五種子平均 logit）在 v39a 段 0 現行旗標裡，
#   沒被拿來訓練的那些（不在熱點堆、亮正常堆、也不在兩邊都有的 299 個）中，最不像熱點的 60 個改成正常。
# 依據：跨群檢驗（c243d24 先登記）平均 AUC 0.699（純度上限約 0.73）；另報 17 個中間命中群（沒拿來訓練）的群層級等級相關（只報）。
# 需要：$AICUP_WORK/v20/hn_r1/poolcnn_scores.json、gan_pools.json、v41a_selected.json、edge_flags_v39a.json（組成虛無補批次）。
import json
import os
import pathlib
import statistics
import subprocess
import sys

W = pathlib.Path(__file__).resolve().parents[2]
T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'
UP = pathlib.Path.home() / 'Downloads/aicup_upload'
sys.path.insert(0, str(W / 'tools/final_chain')); sys.path.insert(0, str(W / 'tools/seg0_blob'))
from chain_guard import load, save  # noqa: E402
import v36a_null  # noqa: E402

N_SEL = 60
D = json.loads((J / 'poolcnn_scores.json').read_text())
SC = {k: statistics.fmean(v) for k, v in zip(D['keys'], D['scores'])}
SEEDS = {k: v for k, v in zip(D['keys'], D['scores'])}
P = json.loads((J / 'gan_pools.json').read_text())
train_keys = set(P['hot_tr'] + P['hot_ho'] + P['low_tr'] + P['low_ho'])
# 兩邊都有的 299 個：重算（gan_pools.py 的定義）
src = (W / 'tools/seg0_blob/fusion_llp.py').read_text(encoding='utf-8')
g = {'__name__': 'fl', '__file__': str(W / 'tools/seg0_blob/fusion_llp.py')}
exec(compile(src[:src.index('ALL = list(range(len(NAMES)))')], 'fusion_llp_prefix', 'exec'), g)
bags = g['bags']
hi = set().union(*(set(m) for n, m, h in bags if h >= 0.6)); lo = set().union(*(set(m) for n, m, h in bags if h <= 0.35))
excluded = train_keys | (hi & lo)
v39 = load(UP / 'v39a_v35d_plus_v38c_seg0boxes/submission.json', '175588b7494a20e66cf10364f2b77a5b')
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
seg0 = {pathlib.Path(f).stem for s in segs if s['seg'] == 0 for f in s['frames']}
clsof = {pathlib.Path(f).stem: ('seg0' if s['seg'] == 0 else ('gray' if s['colored'] == 0 else 'other')) for s in segs for f in s['frames']}
cur = [(k, j) for k, v in v39.items() if '/IR/' in k and pathlib.Path(k).stem in seg0 for j, o in enumerate(v) if o['label'] == 'hotspot']
keys = [f'{pathlib.Path(k).stem}|{j}' for k, j in cur]
assert len(cur) == 782 and all(k in SC for k in keys)
fresh = [i for i, k in enumerate(keys) if k not in excluded]
print('現行旗標 782｜訓練用到的', sum(1 for k in keys if k in train_keys), '｜兩邊都有的', sum(1 for k in keys if k in (hi & lo) and k not in train_keys), '｜沒用到（可挑）', len(fresh))
# 中間命中群（沒拿來訓練）的群層級對照（只報）
mid = [(n, [k for k in m if k in SC], h) for n, m, h in bags if 0.35 < h < 0.6]


def rk(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v)
    for n_, i in enumerate(o):
        r[i] = n_
    return r


ms = [statistics.fmean(SC[k] for k in m) for n, m, h in mid]; hs = [h for n, m, h in mid]
a_, b_ = rk(ms), rk(hs); ma, mb = statistics.fmean(a_), statistics.fmean(b_)
rho = sum((x - ma) * (y - mb) for x, y in zip(a_, b_)) / (sum((x - ma) ** 2 for x in a_) * sum((y - mb) ** 2 for y in b_)) ** 0.5
print(f'中間命中群（{len(mid)} 群、沒拿來訓練）：群平均分數對實測命中的等級相關 {rho:.3f}（只報；群層級、會混到挑選方式）')
for (n, m, h), s in sorted(zip(mid, ms), key=lambda t: t[0][2]):
    print(f'   {n:>24s} 命中 {h:.3f} 平均分數 {s:+.2f} n={len(m)}')
order = sorted(fresh, key=lambda i: (SC[keys[i]], i))
sel_i = order[:N_SEL]; sel = [cur[i] for i in sel_i]; selk = [keys[i] for i in sel_i]
seed_sets = [set(sorted(fresh, key=lambda i: SEEDS[keys[i]][s])[:N_SEL]) for s in range(5)]
ov = [len(seed_sets[a] & seed_sets[b]) for a in range(5) for b in range(a + 1, 5)]
print(f'種子各自最低 {N_SEL} 兩兩重疊：最小 {min(ov)}、中位 {statistics.median(ov)}（隨機約 {N_SEL * N_SEL / len(fresh):.1f}）')
L = lambda n: set(json.loads((W / 'docs/ops' / n).read_text(encoding='utf-8')))  # noqa: E731
v35c, v36a, v36b = L('v35c_list_20261129.json'), L('v36a_list_20261129.json'), L('v36b_list_20261129.json')
for k in v36a - v35c:
    v36a_null.last[k] = ('v36a', 0.475)
for k in v36b - v35c:
    v36a_null.last[k] = ('v36b', 0.68)
for k in json.loads((J / 'v41a_selected.json').read_text(encoding='utf-8'))['crop_keys']:
    v36a_null.last[k] = ('v41a', 0.588)
for k in json.loads((J / 'edge_flags_v39a.json').read_text()):
    v36a_null.last[k] = ('v42a', 0.84)
nl = v36a_null.nulls(selk)
nl_all = v36a_null.nulls([keys[i] for i in fresh])
print('組成虛無：挑出 60', json.dumps(nl, ensure_ascii=False), '｜可挑全體', {k: nl_all[k] for k in ('n', 'null_cell', 'null_batch')})
new = {k: [dict(o) for o in v] for k, v in v39.items()}
for k, j in sel:
    new[k][j] = {'label': 'solar_panel', 'points': v39[k][j]['points']}
diff = [(k, j) for k in v39 for j, (a, b) in enumerate(zip(v39[k], new[k])) if a != b]
assert sorted(diff) == sorted(sel)
combos = lambda d: {(o['label'], o.get('reason')) for v in d.values() for o in v}  # noqa: E731
assert combos(v39) - {('hotspot', None)} <= combos(new) | {('solar_panel', None)}
HOT, NOR, CRK = 0.69115, 0.94317, 0.92636
total = lambda hot: 0.3 + 0.7 * (NOR + hot + CRK) / 3  # noqa: E731
nh = {'seg0': 0, 'other': 0, 'gray': 0}
for k, v in v39.items():
    if '/IR/' in k:
        nh[clsof[pathlib.Path(k).stem]] += sum(o['label'] == 'hotspot' for o in v)
f0, fg = 0.55, 0.37
Pn = f0 * nh['seg0'] + 0.40 * nh['other'] + fg * nh['gray']; G = 1225 * fg; T0 = HOT * (Pn + G) / 2
print('預期總分（0.55／0.37）：', {h: round(total(2 * (T0 - 0.94 * h * f0 * N_SEL) / (Pn - f0 * N_SEL + G)), 5) for h in (0.15, 0.25, 0.368, nl['null_batch'], nl['null_cell'])})
name = 'v45a_v39a_poolcnn_low60'
d = UP / name; d.mkdir(exist_ok=True)
h = save(d / 'submission.json', json.dumps(new, ensure_ascii=False, separators=(',', ':')).encode('utf-8'), None)
kit = T / 'kit'
r = subprocess.run([sys.executable, '-I', str(kit / 'make_submission.py'), '--check', str(d / 'submission.json'), '--test-images', str(kit / 'test_images.csv')], capture_output=True, text=True)
print(name, 'MD5', h, '｜', (r.stdout.strip().splitlines() or [r.stderr[-200:]])[0])
json.dump({'selected': selk}, open(J / 'v45a_selected.json', 'w'))
