# 本機：組 box_gate2_run.py——兩份實際上傳檔的黑區關卡（同 build_box_gate.py 的量法：遮罩放大 8 倍、次像素填框），只跑段 0 的 IR 影像。
# 用法：build_box_gate2.py <基準上傳檔名> <候選上傳檔名>
import ast, json, pathlib, sys
J = pathlib.Path(__file__).resolve().parent
W = pathlib.Path(__file__).resolve().parents[2]
up = pathlib.Path.home() / 'Downloads/aicup_upload'
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
seg0 = {stem(f) for s in segs if s['seg'] == 0 for f in s['frames']}
S = {}
for tag, name in (('base', sys.argv[1]), ('cand', sys.argv[2])):
    d = json.loads((up / name / 'submission.json').read_bytes().decode('utf-8'))
    S[tag] = {k: [o['points'] for o in v] for k, v in d.items() if '/IR/' in k and stem(k) in seg0}
prog = r'''import json, pathlib, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
T = ROOT / 'data/test/9_30_test_set'
S = json.loads(r"""__S__""")
F = 8; acc = {}
for k in S['base']:
    im = cv2.imread(str(T / k), cv2.IMREAD_COLOR)
    nb = (im.max(axis=2) > 16).astype(np.uint8); nb = cv2.morphologyEx(nb, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    nb8 = cv2.resize(nb, (nb.shape[1] * F, nb.shape[0] * F), interpolation=cv2.INTER_NEAREST); nbs = int(nb8.sum())
    for tag in ('base', 'cand'):
        m = np.zeros_like(nb8)
        cv2.fillPoly(m, [np.round(np.asarray(p, np.float64) * F * 8).astype(np.int32) for p in S[tag][k]], 1, lineType=cv2.LINE_8, shift=3)
        a = acc.setdefault(tag, [0, 0, 0, 0]); a[0] += int(m.sum()); a[1] += int((m & (1 - nb8)).sum()); a[2] += nbs; a[3] += int((nb8 & (1 - m)).sum())
print(json.dumps({t: {'spill_frac': round(a[1] / max(a[0], 1), 6), 'uncovered_frac': round(a[3] / max(a[2], 1), 6), 'box_area': a[0]} for t, a in acc.items()}))
'''
prog = prog.replace('__S__', json.dumps(S))
ast.parse(prog)
(J / 'box_gate2_run.py').write_text(prog, encoding='utf-8')
print('ok images', len(S['base']))
