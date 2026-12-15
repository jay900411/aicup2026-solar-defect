# 本機（12/01）：量測檔 v41a——v39a 的段 0 熱點旗標裡，補丁異常分數（DINOv2 補丁＋第 10 近鄰，登記 533aac1）最低的 60 個改成正常。
# 候選池＝v39a 段 0 現行旗標 782 個扣掉右緣直立亮帶型 88 個（11/28 那把尺：細長度 ≥3、半高熱區中心在右三分之一；
#   實測約 0.9）。這個排除是另外加的保護：右緣 26 個的補丁百分位只有 0.549。
# 需要（AICUP_WORK 底下）：v20/hn_r1/patch_anom_out.json（遠端輸出）、v20/hn_r1/band_all_out.json（11/28 量尺輸出），
#   以及 v36a_null.py 用到的格子表、批次帳。檢查：只差這 60 個、只改標籤；覆蓋檢查對 v39a 沒有組合被拿光；官方格式；不覆寫（chain_guard）。
import json
import math
import os
import pathlib
import subprocess
import sys

T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20' / 'hn_r1'
W = pathlib.Path(__file__).resolve().parents[2]
UP = pathlib.Path.home() / 'Downloads/aicup_upload'
sys.path.insert(0, str(W / 'tools/final_chain')); sys.path.insert(0, str(W / 'tools/seg0_blob'))
from chain_guard import load, save  # noqa: E402
import v36a_null  # noqa: E402

NAME = 'v41a_v39a_patchlow60'
v39 = load(UP / 'v39a_v35d_plus_v38c_seg0boxes/submission.json', '175588b7494a20e66cf10364f2b77a5b')
P = json.loads((J / 'patch_anom_out.json').read_text(encoding='utf-8'))['seg0']
band = json.loads((J / 'band_all_out.json').read_text(encoding='utf-8'))['seg0']
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
seg0 = {pathlib.Path(f).stem for s in segs if s['seg'] == 0 for f in s['frames']}
clsof = {pathlib.Path(f).stem: ('seg0' if s['seg'] == 0 else ('gray' if s['colored'] == 0 else 'other')) for s in segs for f in s['frames']}


def cen(p):
    return (sum(a for a, b in p) / len(p), sum(b for a, b in p) / len(p))


byf = {}
for k, (s, q) in P.items():
    byf.setdefault(k.split('|')[0], []).append((cen([tuple(float(v) for v in pt.split(',')) for pt in q.split(';')]), k))
flags = {}
for key, objs in v39.items():
    f = pathlib.Path(key).stem
    if '/IR/' not in key or f not in seg0:
        continue
    for j, o in enumerate(objs):
        if o['label'] != 'hotspot':
            continue
        d, ck = min((math.dist(cen(o['points']), c), kk) for c, kk in byf[f])
        assert d < 4, (f, j, d)
        flags[(key, j)] = ck
assert len(flags) == 782, len(flags)


def right_band(ck):
    b = band.get(ck)
    return bool(b) and b[0] >= 3 and (b[1] + b[3]) / 2 >= 80 * 2 / 3


pool = [kj for kj, ck in flags.items() if not right_band(ck)]
sel = sorted(pool, key=lambda kj: P[flags[kj]][0])[:60]
print('旗標', len(flags), '｜右緣型', len(flags) - len(pool), '｜候選池', len(pool), '｜挑出', len(sel))
new = {k: [dict(o) for o in v] for k, v in v39.items()}
for k, j in sel:
    new[k][j] = {'label': 'solar_panel', 'points': v39[k][j]['points']}
diff = [(k, j) for k in v39 for j, (a, b) in enumerate(zip(v39[k], new[k])) if a != b]
assert sorted(diff) == sorted(sel) and all(v39[k][j]['label'] == 'hotspot' for k, j in diff)
combos = lambda d: {(o['label'], o.get('reason')) for v in d.values() for o in v}  # noqa: E731
assert combos(v39) - {('hotspot', None)} <= combos(new) | {('solar_panel', None)}, '某個（標籤, 成因）組合被拿光'
# 組成虛無（照格／批次知情），補上 v36a 80（0.475）、v36b 60（0.68）兩批
L = lambda n: set(json.loads((W / 'docs/ops' / n).read_text(encoding='utf-8')))  # noqa: E731
v35c, v36a, v36b = L('v35c_list_20261129.json'), L('v36a_list_20261129.json'), L('v36b_list_20261129.json')
for k in v36a - v35c:
    v36a_null.last[k] = ('v36a', 0.475)
for k in v36b - v35c:
    v36a_null.last[k] = ('v36b', 0.68)
nl = v36a_null.nulls([flags[kj] for kj in sel])
print('組成虛無', json.dumps(nl, ensure_ascii=False))
# 預期總分（以 v39a 實測為底，只讓這 60 個依命中 h 變動；兩套換算，0.62 那套已知和 v39a 實測矛盾，僅並列）
HOT, NOR, CRK = 0.69115, 0.94317, 0.92636
total = lambda hot: 0.3 + 0.7 * (NOR + hot + CRK) / 3  # noqa: E731
nh = {'seg0': 0, 'other': 0, 'gray': 0}
for k, v in v39.items():
    if '/IR/' in k:
        nh[clsof[pathlib.Path(k).stem]] += sum(o['label'] == 'hotspot' for o in v)
print('v39a 熱點', nh)
N = 60
for f0, fg in ((0.55, 0.37), (0.62, 0.32)):
    Pn = f0 * nh['seg0'] + 0.40 * nh['other'] + fg * nh['gray']; G = 1225 * fg; T0 = HOT * (Pn + G) / 2
    row = {h: round(total(2 * (T0 - 0.94 * h * f0 * N) / (Pn - f0 * N + G)), 5) for h in (0.2, 0.3, 0.366, nl['null_cell'], nl['null_batch'], 0.6)}
    be = T0 / (0.94 * (Pn + G))  # F 不變的 h（拿掉一個命中 h 的旗標，分子少 0.94h、分母少 1）
    print(f'f0={f0}/fg={fg}：', row, '｜損益平衡 h≈', round(be * 2 / 2, 3))
d = UP / NAME; d.mkdir(exist_ok=True)
b = json.dumps(new, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
h = save(d / 'submission.json', b, None)
kit = T / 'kit'
r = subprocess.run([sys.executable, '-I', str(kit / 'make_submission.py'), '--check', str(d / 'submission.json'), '--test-images', str(kit / 'test_images.csv')], capture_output=True, text=True)
print(NAME, 'MD5', h, '｜', (r.stdout.strip().splitlines() or [r.stderr[-200:]])[0])
json.dump({'selected': [f'{pathlib.Path(k).stem}|{j}' for k, j in sel], 'crop_keys': [flags[kj] for kj in sel]},
          open(J / 'v41a_selected.json', 'w'), ensure_ascii=False)
