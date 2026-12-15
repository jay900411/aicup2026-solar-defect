# 本機：v38 候選＝v35c 的標籤與 EO 框不動，IR 框換成「偏差校正的雙偵測器平均框」：
#   v26 的 ens2flip/hyb 框（已對齊 v25 的角點順序；不合格的 536 個本來就保留現行框），偽彩色影像（含段 0）每條邊往內收 δ（依 ens_bias.py 量到的
#   內部邊／外緣邊平均外擴：段 0 +0.097／+0.098、其他偽彩色 +0.114／+0.089），灰階不收（平均外擴 ≈0）。只用自家兩份上傳檔，不讀任何標註。
import hashlib, json, math, pathlib, subprocess, sys
up = pathlib.Path(__import__('os').environ.get('AICUP_UPLOAD') or pathlib.Path.home() / 'Downloads/aicup_upload')
W = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(W / 'tools/final_chain'))
from chain_guard import load, save  # noqa: E402  （12/01 加：輸入核 MD5、輸出不覆寫不同內容）
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
col = {stem(f): s['colored'] for s in segs for f in s['frames']}; seg = {stem(f): s['seg'] for s in segs for f in s['frames']}
v25 = load(up / 'v25_eoms_glob_crack1/submission.json', '300658af95cf1bae189b9925c3625e5e')
v26 = load(up / 'v26_ir_ens2flip/submission.json', '69c3835f66d212e39c9f4883eacb8056')
v35c = load(up / 'v35c_v34k_plus_rest103/submission.json', '4008aa2c306fcfdff4864c75b313e7c1')
DELTA = {('seg0', 'inner'): 0.097, ('seg0', 'outer'): 0.098, ('color', 'inner'): 0.114, ('color', 'outer'): 0.089}
for k in v35c:
    assert [o['points'] for o in v35c[k]] == [o['points'] for o in v25[k]], k  # v35c 的框和 v25 逐字相同，只差標籤


def side_info(q):
    cx = sum(p[0] for p in q) / 4; cy = sum(p[1] for p in q) / 4; out = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]; tx, ty = b[0] - a[0], b[1] - a[1]; L = math.hypot(tx, ty) or 1.0
        nx, ny = ty / L, -tx / L; mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        if (mx - cx) * nx + (my - cy) * ny < 0:
            nx, ny = -nx, -ny
        out.append((a, b, (nx, ny), (mx, my), L))
    return out


def shrink(q, ds):
    S = side_info(q); lines = []
    for (a, b, (nx, ny), _, _), d in zip(S, ds):
        lines.append(((a[0] - d * nx, a[1] - d * ny), (b[0] - b[0] + (b[0] - a[0]), b[1] - b[1] + (b[1] - a[1]))))  # 點、方向
    pts = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]   # 角 i 在邊 i-1 與邊 i 的交點
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-9:
            return None
        t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
        pts.append([round(p1[0] + t * d1[0], 1), round(p1[1] + t * d1[1], 1)])
    return pts


out = {}; n_ir = n_changed = n_keep = 0
for k, objs in v35c.items():
    if '/IR/' not in k:
        out[k] = objs; continue
    s = stem(k); typ = 'seg0' if seg.get(s) == 0 else ('color' if col.get(s) else 'gray')
    mids = [si[3] for o in v25[k] for si in side_info(o['points'])]
    new = []
    for o35, o26 in zip(objs, v26[k]):
        n_ir += 1; q = o26['points']
        if typ != 'gray' and q != o35['points']:
            S = side_info(q); ds = []
            for (_, _, _, m, L) in S:
                inner = any(math.hypot(mm[0] - m[0], mm[1] - m[1]) < 0.25 * L for mm in mids if mm != m)
                ds.append(DELTA[(typ, 'inner' if inner else 'outer')])
            q2 = shrink(q, ds)
            q = q2 if q2 is not None else o35['points']
        if q == o35['points']:
            n_keep += 1
        else:
            n_changed += 1
        oo = dict(o35); oo['points'] = q; new.append(oo)
    out[k] = new
name = 'v38_v35c_irens_biascorr'
d = up / name; d.mkdir(exist_ok=True)
b = json.dumps(out, ensure_ascii=False, separators=(',', ':')).encode('utf-8'); h = save(d / 'submission.json', b, '8721d29d7d8ffd1f53f419a141b645bf')
print('IR 物件', n_ir, '換框', n_changed, '保留現行框', n_keep, 'MD5', h)
