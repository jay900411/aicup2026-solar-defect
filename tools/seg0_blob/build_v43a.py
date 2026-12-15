# 本機（12/01）：量測檔 v43a——融合判斷器第二版（B＋2f 名次＋模板殘差 rz；只用旗標內 23 群做群標籤學習，λ＝1；
#   12/01 04:19 留一群 MAE 0.106 為各組合最低）在 v39a 段 0 現行旗標裡預測最低的 60 個改成正常。上傳就是量尺（11/21、12/01 定的做法）。
# 需要（AICUP_WORK 底下）：同 stick_check_llp.py；另加 v20/hn_r1 的 v41a_selected、edge_flags_v39a（給組成虛無補批次）。
# 檢查：只差這 60 個、只改標籤；（標籤, 成因）組合沒被拿光；官方格式；不覆寫（chain_guard）。覆蓋檢查另跑。
import json
import os
import pathlib
import subprocess
import sys

import numpy as np

W = pathlib.Path(__file__).resolve().parents[2]
T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'
UP = pathlib.Path.home() / 'Downloads/aicup_upload'
src = (W / 'tools/seg0_blob/stick_check_llp.py').read_text(encoding='utf-8')
g = {'__name__': 'sc', '__file__': str(W / 'tools/seg0_blob/stick_check_llp.py')}
exec(compile(src[:src.index('res = {}')], 'stick_prefix', 'exec'), g)
F, FI, bags, fit = g['F'], g['FI'], g['bags'], g['fit']
w, c, Xa = fit(bags, ['B', '2f', 'rz'], 1.0)
pred = 1 / (1 + np.exp(-(Xa @ w + c)))
print('係數（B, 2f, rz）', [round(float(x), 3) for x in w], 'c', round(float(c), 3), '｜群數', len(bags))
sys.path.insert(0, str(W / 'tools/final_chain')); sys.path.insert(0, str(W / 'tools/seg0_blob'))
from chain_guard import load, save  # noqa: E402
import v36a_null  # noqa: E402
v39 = load(UP / 'v39a_v35d_plus_v38c_seg0boxes/submission.json', '175588b7494a20e66cf10364f2b77a5b')
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
seg0 = {pathlib.Path(f).stem for s in segs if s['seg'] == 0 for f in s['frames']}
clsof = {pathlib.Path(f).stem: ('seg0' if s['seg'] == 0 else ('gray' if s['colored'] == 0 else 'other')) for s in segs for f in s['frames']}
cur = [(k, j) for k, v in v39.items() if '/IR/' in k and pathlib.Path(k).stem in seg0 for j, o in enumerate(v) if o['label'] == 'hotspot']
keys = [f'{pathlib.Path(k).stem}|{j}' for k, j in cur]  # v39a 段 0 編號＝v5c 編號（12/01 已核）
assert len(cur) == 782 and all(x in FI for x in keys), (len(cur), sum(x not in FI for x in keys))
order = sorted(range(len(cur)), key=lambda i: pred[FI[keys[i]]])
sel = [cur[i] for i in order[:60]]; selk = [keys[i] for i in order[:60]]
pm = float(np.mean([pred[FI[k]] for k in selk])); pa = float(np.mean([pred[FI[k]] for k in keys]))
print(f'模型預測：挑出 60 個平均 {pm:.3f}｜現行 782 個平均 {pa:.3f}')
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
for f0, fg in ((0.55, 0.37),):
    P = f0 * nh['seg0'] + 0.40 * nh['other'] + fg * nh['gray']; G = 1225 * fg; T0 = HOT * (P + G) / 2
    print('預期總分（0.55／0.37）：', {h: round(total(2 * (T0 - 0.94 * h * f0 * 60) / (P - f0 * 60 + G)), 5)
                                   for h in (0.2, 0.3, 0.368, round(pm, 3), nl['null_batch'], nl['null_cell'])})
name = 'v43a_v39a_fusion2_low60'
d = UP / name; d.mkdir(exist_ok=True)
h = save(d / 'submission.json', json.dumps(new, ensure_ascii=False, separators=(',', ':')).encode('utf-8'), None)
kit = T / 'kit'
r = subprocess.run([sys.executable, '-I', str(kit / 'make_submission.py'), '--check', str(d / 'submission.json'), '--test-images', str(kit / 'test_images.csv')], capture_output=True, text=True)
print(name, 'MD5', h, '｜', (r.stdout.strip().splitlines() or [r.stderr[-200:]])[0])
json.dump({'selected': selk}, open(J / 'v43a_selected.json', 'w'))
