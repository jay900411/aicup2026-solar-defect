# 本機（12/01）：量測檔 v44a——臂 2fgan（2f 配方、只把模擬切片換成對抗式精修版）在 v39a 段 0 現行旗標裡「最不像熱點」的 60 個改成正常。
# 名次照 2f 當年的算法（arm2f_seg0_uses.py）：每個種子在旗標內排名（0＝最不像），三種子平均。
# 需要：$AICUP_WORK/v20/hn_r1/arm2fgan_seg0.json（gan_arm_scores_remote.py 的輸出）、arm2f_flag_rank.json（2f 當年的旗標名次，對照用）、
#   v41a_selected.json、edge_flags_v39a.json（組成虛無補批次）。
# 檢查：只差這 60 個、只改標籤；（標籤, 成因）組合沒被拿光；官方格式；不覆寫（chain_guard）。覆蓋檢查另跑。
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
SCORES = sys.argv[1] if len(sys.argv) > 1 else 'arm2fgan_seg0.json'  # 12/01 第二版：arm2fganall_seg0.json
S = json.loads((J / SCORES).read_text(encoding='utf-8'))
v39 = load(UP / 'v39a_v35d_plus_v38c_seg0boxes/submission.json', '175588b7494a20e66cf10364f2b77a5b')
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
seg0 = {pathlib.Path(f).stem for s in segs if s['seg'] == 0 for f in s['frames']}
clsof = {pathlib.Path(f).stem: ('seg0' if s['seg'] == 0 else ('gray' if s['colored'] == 0 else 'other')) for s in segs for f in s['frames']}
cur = [(k, j) for k, v in v39.items() if '/IR/' in k and pathlib.Path(k).stem in seg0 for j, o in enumerate(v) if o['label'] == 'hotspot']
keys = [f'{pathlib.Path(k).stem}|{j}' for k, j in cur]  # v39a 段 0 編號＝v5c 編號（12/01 已核）
assert len(cur) == 782 and all(k in S for k in keys), (len(cur), sum(k not in S for k in keys))


def rank(a):
    o = sorted(range(len(a)), key=lambda i: a[i]); r = [0.0] * len(a)
    for n, i in enumerate(o):
        r[i] = n / (len(a) - 1)
    return r


per = [rank([S[k][s] for k in keys]) for s in range(3)]
mr = [statistics.fmean(z) for z in zip(*per)]
order = sorted(range(len(keys)), key=lambda i: (mr[i], i))
sel = [cur[i] for i in order[:N_SEL]]; selk = [keys[i] for i in order[:N_SEL]]
seed_sets = [set(keys[i] for i in sorted(range(len(keys)), key=lambda i: per[s][i])[:N_SEL]) for s in range(3)]
print('種子各自最低 %d 兩兩重疊：' % N_SEL, [len(seed_sets[a] & seed_sets[b]) for a, b in ((0, 1), (0, 2), (1, 2))], '（隨機約 %.1f）' % (N_SEL * N_SEL / 782))
r2f = json.loads((J / 'arm2f_flag_rank.json').read_text())
rk = lambda v: rank(v)  # noqa: E731
a_ = rk([mr[i] for i in range(len(keys))]); b_ = rk([r2f[k] for k in keys])
ma, mb = statistics.fmean(a_), statistics.fmean(b_)
rho = sum((x - ma) * (y - mb) for x, y in zip(a_, b_)) / (sum((x - ma) ** 2 for x in a_) * sum((y - mb) ** 2 for y in b_)) ** 0.5
print(f'和 2f 旗標名次的等級相關 {rho:.3f}；挑出 60 個的 2f 名次平均 {statistics.fmean(r2f[k] for k in selk):.3f}')
# 新資訊檢查（12/01：重訓出分類器後、登記前，先看它和現行分類器 B 的名次相關與重疊，很像就是 B 的翻版，量不到新東西）
Bsc = json.loads((J / 'b_seg0_scores.json').read_text())['scores']
b_ = rk([Bsc[k] for k in keys]); mb2 = statistics.fmean(b_)
rhoB = sum((x - ma) * (y - mb2) for x, y in zip(a_, b_)) / (sum((x - ma) ** 2 for x in a_) * sum((y - mb2) ** 2 for y in b_)) ** 0.5
lowB = set(sorted(keys, key=lambda k: Bsc[k])[:N_SEL]); low2f = set(sorted(keys, key=lambda k: r2f[k])[:N_SEL])
old = {n: set(json.loads((J / f'{n}_selected.json').read_text())['selected']) for n in ('v43a', 'v45a') if (J / f'{n}_selected.json').exists()}
print(f'和 B 的等級相關 {rhoB:.3f}；挑出的 60 個和 B 最低 60 重疊 {len(set(selk) & lowB)}、和 2f 最低 60 重疊 {len(set(selk) & low2f)}、'
      + '、'.join(f'和 {n} 重疊 {len(set(selk) & s)}' for n, s in old.items()) + f'（隨機約 {N_SEL * N_SEL / len(keys):.1f}）')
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
# v43a 若在這之前上傳並判讀，要把它那 60 個的實測命中補進上面的批次帳（目前還沒上傳）。
nl = v36a_null.nulls(selk)
print('組成虛無', json.dumps(nl, ensure_ascii=False))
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
P = f0 * nh['seg0'] + 0.40 * nh['other'] + fg * nh['gray']; G = 1225 * fg; T0 = HOT * (P + G) / 2
print('預期總分（0.55／0.37）：', {h: round(total(2 * (T0 - 0.94 * h * f0 * N_SEL) / (P - f0 * N_SEL + G)), 5) for h in (0.17, 0.25, 0.368, nl['null_batch'], nl['null_cell'])})
name = sys.argv[2] if len(sys.argv) > 2 else 'v44a_v39a_arm2fgan_low60'
d = UP / name; d.mkdir(exist_ok=True)
h = save(d / 'submission.json', json.dumps(new, ensure_ascii=False, separators=(',', ':')).encode('utf-8'), None)
kit = T / 'kit'
r = subprocess.run([sys.executable, '-I', str(kit / 'make_submission.py'), '--check', str(d / 'submission.json'), '--test-images', str(kit / 'test_images.csv')], capture_output=True, text=True)
print(name, 'MD5', h, '｜', (r.stdout.strip().splitlines() or [r.stderr[-200:]])[0])
json.dump({'selected': selk}, open(J / 'v44a_selected.json', 'w'))
