# 本機（12/01）：量測檔 v42a——v39a 的段 0 熱點旗標裡，框離影像邊緣 <4 px（被畫面邊緣切到或貼邊）的 30 個改成正常。
# 依據（訓練集官方標註，tmp/v20/hn_r1/train_edge_hotlook_remote.py）：同樣「看起來熱」（intra_max ≥ 各航次熱點列第 5 百分位）的模組，
#   在影像邊緣被標成熱點的比例只有畫面內的 1/2～1/6（G04 0.14 對 0.67、G03 0.11 對 0.54、G01 0.03 對 0.17、G02 0.44 對 0.91）。
# 規則是全面套用的幾何條件（段 0 IR 影像 640×512），不看個別影像內容。
# 檢查：只差這些物件、只改標籤；（標籤, 成因）組合沒被拿光；覆蓋檢查另跑；官方格式；不覆寫（chain_guard）。
import json
import os
import pathlib
import subprocess
import sys

T = pathlib.Path(os.environ['AICUP_WORK'])
W = pathlib.Path(__file__).resolve().parents[2]
UP = pathlib.Path.home() / 'Downloads/aicup_upload'
sys.path.insert(0, str(W / 'tools/final_chain')); sys.path.insert(0, str(W / 'tools/seg0_blob'))
from chain_guard import load, save  # noqa: E402
import v36a_null  # noqa: E402

NAME = 'v42a_v39a_seg0edge30'
v39 = load(UP / 'v39a_v35d_plus_v38c_seg0boxes/submission.json', '175588b7494a20e66cf10364f2b77a5b')
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
seg0 = {pathlib.Path(f).stem for s in segs if s['seg'] == 0 for f in s['frames']}
clsof = {pathlib.Path(f).stem: ('seg0' if s['seg'] == 0 else ('gray' if s['colored'] == 0 else 'other')) for s in segs for f in s['frames']}


def margin(p, w=640.0, h=512.0):
    return min(min(x for x, y in p), min(y for x, y in p), w - max(x for x, y in p), h - max(y for x, y in p))


xs = [x for k, v in v39.items() if '/IR/' in k and pathlib.Path(k).stem in seg0 for o in v for x, y in o['points']]
ys = [y for k, v in v39.items() if '/IR/' in k and pathlib.Path(k).stem in seg0 for o in v for x, y in o['points']]
assert max(xs) < 640 and max(ys) < 512, (max(xs), max(ys))
sel = [(k, j) for k, v in v39.items() if '/IR/' in k and pathlib.Path(k).stem in seg0
       for j, o in enumerate(v) if o['label'] == 'hotspot' and margin(o['points']) < 4]
print('段 0 貼邊熱點旗標', len(sel))
new = {k: [dict(o) for o in v] for k, v in v39.items()}
for k, j in sel:
    new[k][j] = {'label': 'solar_panel', 'points': v39[k][j]['points']}
diff = [(k, j) for k in v39 for j, (a, b) in enumerate(zip(v39[k], new[k])) if a != b]
assert sorted(diff) == sorted(sel)
combos = lambda d: {(o['label'], o.get('reason')) for v in d.values() for o in v}  # noqa: E731
assert combos(v39) - {('hotspot', None)} <= combos(new) | {('solar_panel', None)}, '某個（標籤, 成因）組合被拿光'
keys = [f'{pathlib.Path(k).stem}|{j}' for k, j in sel]  # v39a 編號＝v25 編號＝v5c 編號（段 0，12/01 已核）
nl = v36a_null.nulls(keys)
print('組成虛無', json.dumps(nl, ensure_ascii=False))
HOT, NOR, CRK = 0.69115, 0.94317, 0.92636
total = lambda hot: 0.3 + 0.7 * (NOR + hot + CRK) / 3  # noqa: E731
nh = {'seg0': 0, 'other': 0, 'gray': 0}
for k, v in v39.items():
    if '/IR/' in k:
        nh[clsof[pathlib.Path(k).stem]] += sum(o['label'] == 'hotspot' for o in v)
N = len(sel)
for f0, fg in ((0.55, 0.37), (0.62, 0.32)):
    P = f0 * nh['seg0'] + 0.40 * nh['other'] + fg * nh['gray']; G = 1225 * fg; T0 = HOT * (P + G) / 2
    row = {h: round(total(2 * (T0 - 0.94 * h * f0 * N) / (P - f0 * N + G)), 5) for h in (0.10, 0.15, 0.25, 0.368, nl['null_batch'], nl['null_cell'])}
    print(f'f0={f0}/fg={fg}：', row)
d = UP / NAME; d.mkdir(exist_ok=True)
b = json.dumps(new, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
h = save(d / 'submission.json', b, None)
kit = T / 'kit'
r = subprocess.run([sys.executable, '-I', str(kit / 'make_submission.py'), '--check', str(d / 'submission.json'), '--test-images', str(kit / 'test_images.csv')], capture_output=True, text=True)
print(NAME, 'MD5', h, '｜', (r.stdout.strip().splitlines() or [r.stderr[-200:]])[0])
