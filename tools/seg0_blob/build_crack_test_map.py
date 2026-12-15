# 本機：組 crack_test_map_run.py（經 stdin 送 5090，只讀測試影像的尺寸）。
# 測試集：v35c 的 57 個 EO 裂縫預測，用訓練集擬合的 EO→IR 正規化座標換算（x_ir＝1.368·x_eo−0.156，y_ir＝1.116·y_eo−0.07；
# 訓練集 119 對單裂縫單熱點影格擬合，相關 0.993／0.871）映到 IR，找最近的 IR 預測物件（序號＝旗標編號），
# 記它在 v35c 的標籤、是否段 0 旗標、是否在 v35c 的拿掉名單、最近與次近的距離（以該影格 IR 物件短邊中位數為單位）。
import ast, json, pathlib
J = pathlib.Path(__file__).resolve().parent
W = pathlib.Path(__file__).resolve().parents[2]
up = pathlib.Path.home() / 'Downloads/aicup_upload'
d = json.loads((up / 'v35c_v34k_plus_rest103' / 'submission.json').read_bytes().decode('utf-8'))
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
eo = {stem(k): k for k in d if '/EO/' in k}; ir = {stem(k): k for k in d if '/IR/' in k}
frames = sorted({stem(k) for k in d if '/EO/' in k and any(o['label'] == 'crack' for o in d[k])})
data = {s: {'eo_key': eo[s], 'ir_key': ir[s], 'cracks': [o['points'] for o in d[eo[s]] if o['label'] == 'crack'],
            'ir': [[o['label'], o['points']] for o in d[ir[s]]]} for s in frames}
nmod = sum(len(d[k]) for k in ir.values()); nhot = sum(o['label'] == 'hotspot' for k in ir.values() for o in d[k])
src = (J / 'seg0_flags_arm_run_d.py').read_text(encoding='utf-8')
FLAGS = json.loads(src.split('FLAGS = json.loads(r"""')[1].split('""")')[0])
removed = json.loads((J / 'v35c_list.json').read_text()) + json.loads((J / 'v33a_sets.json').read_text())['remove']
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
seg_of = {stem(f): s['seg'] for s in segs for f in s['frames']}
prog = r'''import json, pathlib, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
T = ROOT / 'data/test/9_30_test_set'
D = json.loads(r"""__D__"""); FL = set(json.loads(r"""__FL__""")); RM = set(json.loads(r"""__RM__""")); SEG = json.loads(r"""__SEG__""")
def size(k):
    im = cv2.imread(str(T / k), cv2.IMREAD_UNCHANGED); return im.shape[1], im.shape[0]
rows = []
for s, v in D.items():
    we, he = size(v['eo_key']); wi, hi = size(v['ir_key'])
    cs = [np.asarray(p, np.float32).mean(0) for _, p in v['ir']]
    sh = []
    for _, p in v['ir']:
        (cx, cy), (w, h), a = cv2.minAreaRect(np.asarray(p, np.float32)); sh.append(min(w, h))
    ms = float(np.median(sh)) if sh else 1.0
    for ci, p in enumerate(v['cracks']):
        c = np.asarray(p, np.float32).mean(0); xe, ye = c[0] / we, c[1] / he
        xi, yi = (1.368 * xe - 0.156) * wi, (1.116 * ye - 0.07) * hi
        dd = sorted((float(np.hypot(xi - q[0], yi - q[1])) / ms, j) for j, q in enumerate(cs))
        j = dd[0][1]; key = f'{s}|{j}'
        rows.append({'stem': s, 'seg': SEG.get(s), 'crack': ci, 'ir_idx': j, 'label_v35c': v['ir'][j][0], 'd1': round(dd[0][0], 2), 'd2': round(dd[1][0], 2) if len(dd) > 1 else None,
                     'is_seg0_flag': key in FL, 'removed_in_v35c': key in RM, 'inside_ir': bool(0 <= xi < wi and 0 <= yi < hi)})
print(json.dumps(rows, ensure_ascii=False))
'''
prog = prog.replace('__D__', json.dumps(data)).replace('__FL__', json.dumps(FLAGS)).replace('__RM__', json.dumps(removed)).replace('__SEG__', json.dumps(seg_of))
ast.parse(prog)
assert '<HOST_ACCOUNT>' not in prog
(J / 'crack_test_map_run.py').write_text(prog, encoding='utf-8')
print('ok frames', len(frames), 'cracks', sum(len(v['cracks']) for v in data.values()), 'IR objects', nmod, 'IR hotspot', nhot, 'base rate', round(nhot / nmod, 4))
