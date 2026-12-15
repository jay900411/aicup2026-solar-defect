# 本機（純 Python）：任務 #191 偏差校正的 IR 框平均——量 v26（ens2flip/hyb，雙偵測器翻轉平均）相對 v25（現行 orig/hyb）的逐邊外擴量，
# 依「偽彩色／灰階」與「內部邊（有鄰框）／外緣邊」分組；也量框中心位移。只用我們自己的兩份上傳檔，不讀任何標註。
import collections, json, math, pathlib, statistics
up = pathlib.Path(__import__('os').environ.get('AICUP_UPLOAD') or pathlib.Path.home() / 'Downloads/aicup_upload')
W = pathlib.Path(__file__).resolve().parents[2]
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
col = {stem(f): s['colored'] for s in segs for f in s['frames']}
seg = {stem(f): s['seg'] for s in segs for f in s['frames']}
v25 = json.loads((up / 'v25_eoms_glob_crack1/submission.json').read_bytes().decode('utf-8'))
v26 = json.loads((up / 'v26_ir_ens2flip/submission.json').read_bytes().decode('utf-8'))


def sides(q):
    out = []
    cx = sum(p[0] for p in q) / 4; cy = sum(p[1] for p in q) / 4
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        tx, ty = b[0] - a[0], b[1] - a[1]; L = math.hypot(tx, ty) or 1.0
        nx, ny = ty / L, -tx / L
        if (mx - cx) * nx + (my - cy) * ny < 0:
            nx, ny = -nx, -ny
        out.append(((mx, my), (nx, ny), L))
    return out


agg = collections.defaultdict(list); cshift = collections.defaultdict(list); n_same = 0; n = 0
for k in v25:
    if '/IR/' not in k:
        continue
    A, B = v25[k], v26[k]; s = stem(k)
    typ = ('seg0' if seg.get(s) == 0 else ('color' if col.get(s) else 'gray'))
    mids_all = [sd[0] for o in A for sd in sides(o['points'])]
    for oa, ob in zip(A, B):
        n += 1
        if oa['points'] == ob['points']:
            n_same += 1
        sa, sb = sides(oa['points']), sides(ob['points'])
        for (ma, na, La), (mb, nb, Lb) in zip(sa, sb):
            off = (mb[0] - ma[0]) * na[0] + (mb[1] - ma[1]) * na[1]
            inner = any(math.hypot(m[0] - ma[0], m[1] - ma[1]) < 0.25 * La and m != ma for m in mids_all)
            agg[(typ, 'inner' if inner else 'outer')].append(off)
        ca = [sum(p[i] for p in oa['points']) / 4 for i in (0, 1)]; cb = [sum(p[i] for p in ob['points']) / 4 for i in (0, 1)]
        cshift[typ].append((cb[0] - ca[0], cb[1] - ca[1]))
print('IR 物件', n, '其中 v26 與 v25 完全相同（保留現行框）', n_same)
for key in sorted(agg):
    v = agg[key]
    print('%-18s 邊數 %6d  平均外擴 %+.3f px  中位 %+.3f  p10 %+.2f p90 %+.2f' % (key, len(v), statistics.mean(v), statistics.median(v), sorted(v)[len(v) // 10], sorted(v)[9 * len(v) // 10]))
for t, v in cshift.items():
    print('%-6s 中心位移 平均 dx %+.3f dy %+.3f' % (t, statistics.mean(x for x, _ in v), statistics.mean(y for _, y in v)))
