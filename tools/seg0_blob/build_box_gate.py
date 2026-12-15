# 本機：組 box_gate_run.py（經 stdin 送 5090，只讀測試 IR 影像）。v38 上傳前的不看答案關卡（11/30 加）：
#   每張 IR 影像，非黑遮罩（最大通道 >16、開運算）放大 8 倍；三組框（現行 v35c、未修正 v26、修正 v38）各用次像素（shift=3）填滿，
#   量「框蓋到黑區的面積比」與「非黑區沒被框蓋到的比例」，依成像（段 0、其他偽彩色、灰階）加總。
#   規則（看結果前寫定）：v38 在三種成像上兩個量都不能比現行差；未修正的 v26 應在偽彩色的「蓋到黑區」上比現行差（關卡有鑑別力的對照）。
import ast, json, pathlib
J = pathlib.Path(__file__).resolve().parent
W = pathlib.Path(__file__).resolve().parents[2]
up = pathlib.Path.home() / 'Downloads/aicup_upload'
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
typ = {stem(f): ('seg0' if s['seg'] == 0 else ('color' if s['colored'] else 'gray')) for s in segs for f in s['frames']}
S = {}
for tag, name in (('cur', 'v35c_v34k_plus_rest103'), ('v26', 'v26_ir_ens2flip'), ('v38', 'v38_v35c_irens_biascorr')):
    d = json.loads((up / name / 'submission.json').read_bytes().decode('utf-8'))
    S[tag] = {k: [o['points'] for o in v] for k, v in d.items() if '/IR/' in k}
prog = r'''import json, pathlib, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
T = ROOT / 'data/test/9_30_test_set'
S = json.loads(r"""__S__"""); TYP = json.loads(r"""__T__""")
F = 8; acc = {}
for k in S['cur']:
    im = cv2.imread(str(T / k), cv2.IMREAD_COLOR)
    nb = (im.max(axis=2) > 16).astype(np.uint8); nb = cv2.morphologyEx(nb, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    nb8 = cv2.resize(nb, (nb.shape[1] * F, nb.shape[0] * F), interpolation=cv2.INTER_NEAREST)
    t = TYP.get(pathlib.Path(k).stem, 'gray'); nbs = int(nb8.sum())
    for tag in ('cur', 'v26', 'v38'):
        m = np.zeros_like(nb8)
        polys = [np.round(np.asarray(p, np.float64) * F * 8).astype(np.int32) for p in S[tag][k]]
        cv2.fillPoly(m, polys, 1, lineType=cv2.LINE_8, shift=3)
        bs = int(m.sum()); spill = int((m & (1 - nb8)).sum()); unc = int((nb8 & (1 - m)).sum())
        a = acc.setdefault((t, tag), [0, 0, 0, 0]); a[0] += bs; a[1] += spill; a[2] += nbs; a[3] += unc
out = {f'{t}|{tag}': {'box_area': v[0], 'spill_frac': round(v[1] / max(v[0], 1), 6), 'nonblack': v[2], 'uncovered_frac': round(v[3] / max(v[2], 1), 6)} for (t, tag), v in acc.items()}
print(json.dumps(out))
'''
prog = prog.replace('__S__', json.dumps(S)).replace('__T__', json.dumps(typ))
ast.parse(prog)
assert '<HOST_ACCOUNT>' not in prog
(J / 'box_gate_run.py').write_text(prog, encoding='utf-8')
print('ok bytes', len(prog))
