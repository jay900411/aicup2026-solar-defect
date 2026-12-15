# 本機：組 box_gap_run.py（經 stdin 送 5090，只讀測試影像）。任務 #191（11/29：查框還能不能改進）：
# 官方測試影像在標註框以外已塗黑。對 v35c 的所有預測框（IR、EO，全部類別）量：
#   ① 非黑區被預測框蓋到的比例；② 非黑區裡沒被蓋到、面積 ≥ 該影像預測框面積中位數 0.3 倍的連通塊（可能漏框）；
#   ③ 預測框裡非黑比例 < 0.3 的框（可能多框）。依航段、模態統計，列最大的幾個。
import ast, json, pathlib
J = pathlib.Path(__file__).resolve().parent
W = pathlib.Path(__file__).resolve().parents[2]
up = pathlib.Path.home() / 'Downloads/aicup_upload'
d = json.loads((up / 'v35c_v34k_plus_rest103' / 'submission.json').read_bytes().decode('utf-8'))
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
seg_of = {pathlib.Path(f).stem: s['seg'] for s in segs for f in s['frames']}
slim = {k: [[o['label'][0], o['points']] for o in v] for k, v in d.items()}
prog = r'''import json, pathlib, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
T = ROOT / 'data/test/9_30_test_set'
D = json.loads(r"""__D__"""); SEG = json.loads(r"""__SEG__""")
rows, gaps, spur = [], [], []
for k, objs in D.items():
    im = cv2.imread(str(T / k), cv2.IMREAD_COLOR)
    if im is None:
        continue
    nb = (im.max(axis=2) > 16).astype(np.uint8)
    nb = cv2.morphologyEx(nb, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    bx = np.zeros_like(nb); areas = []
    for lab, p in objs:
        P = np.round(np.asarray(p, np.float32)).astype(np.int32); cv2.fillPoly(bx, [P], 1); areas.append(cv2.contourArea(P.astype(np.float32)))
    med = float(np.median(areas)) if areas else 0.0
    nba = int(nb.sum()); cov = float((nb & bx).sum()) / max(nba, 1); spill = float((bx & (1 - nb)).sum()) / max(int(bx.sum()), 1)
    mod = 'IR' if '/IR/' in k else 'EO'; stem = pathlib.Path(k).stem
    rows.append([stem, mod, SEG.get(stem), nba, round(cov, 4), round(spill, 4), len(objs), med])
    un = (nb & (1 - bx)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(un, connectivity=4)
    for i in range(1, n):
        a = int(st[i, cv2.CC_STAT_AREA])
        if med > 0 and a >= 0.3 * med:
            gaps.append([stem, mod, SEG.get(stem), a, round(a / med, 2), int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3])])
    for j, (labc, p) in enumerate(objs):
        m = np.zeros_like(nb); cv2.fillPoly(m, [np.round(np.asarray(p, np.float32)).astype(np.int32)], 1)
        s = int(m.sum())
        if s > 0:
            f = float((m & nb).sum()) / s
            if f < 0.3:
                spur.append([stem, mod, SEG.get(stem), j, labc, round(f, 3), s])
print(json.dumps({'rows': rows, 'gaps': gaps, 'spur': spur}))
'''
prog = prog.replace('__D__', json.dumps(slim)).replace('__SEG__', json.dumps(seg_of))
ast.parse(prog)
assert '<HOST_ACCOUNT>' not in prog
(J / 'box_gap_run.py').write_text(prog, encoding='utf-8')
print('ok images', len(slim), 'bytes', len(prog))
