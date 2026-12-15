# 本機：v38b（v38 的修正版）——v38 用「邊中點」量偏差，收完總面積仍比現行大 0.13～0.19%，
# 在其他偽彩色與灰階的「蓋到黑區」關卡沒過。v38b：
#   ① 偽彩色（段 0、其他偽彩色）：在 v38 框上再每邊收 δ2，δ2＝（v38 總面積−現行總面積）／v38 總周長，依成像分開算 → 總面積和現行相同；
#   ② 灰階：改回現行框（平均框在黑區關卡上看不出好處）。EO、標籤、成因句不動。只用自家上傳檔，不讀任何標註。
import hashlib, importlib.util, json, math, pathlib
J = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('b38', J / 'build_v38_boxes.py')
up = pathlib.Path.home() / 'Downloads/aicup_upload'
W = pathlib.Path(__file__).resolve().parents[2]
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
col = {stem(f): s['colored'] for s in segs for f in s['frames']}; seg = {stem(f): s['seg'] for s in segs for f in s['frames']}
cur = json.loads((up / 'v35c_v34k_plus_rest103/submission.json').read_bytes().decode('utf-8'))
v38 = json.loads((up / 'v38_v35c_irens_biascorr/submission.json').read_bytes().decode('utf-8'))
typ = lambda k: 'seg0' if seg.get(stem(k)) == 0 else ('color' if col.get(stem(k)) else 'gray')  # noqa: E731


def area(q):
    return abs(0.5 * sum(q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1] for i in range(4)))


def perim(q):
    return sum(math.hypot(q[(i + 1) % 4][0] - q[i][0], q[(i + 1) % 4][1] - q[i][1]) for i in range(4))


def side_info(q):
    cx = sum(p[0] for p in q) / 4; cy = sum(p[1] for p in q) / 4; out = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]; tx, ty = b[0] - a[0], b[1] - a[1]; L = math.hypot(tx, ty) or 1.0
        nx, ny = ty / L, -tx / L; mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        if (mx - cx) * nx + (my - cy) * ny < 0:
            nx, ny = -nx, -ny
        out.append((a, b, (nx, ny)))
    return out


def shrink(q, d, nd=3):
    lines = [((a[0] - d * n[0], a[1] - d * n[1]), (b[0] - a[0], b[1] - a[1])) for a, b, n in side_info(q)]
    pts = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-9:
            return None
        t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
        pts.append([round(p1[0] + t * d1[0], nd), round(p1[1] + t * d1[1], nd)])
    return pts


A = {}
for k in cur:
    if '/IR/' not in k:
        continue
    t = typ(k)
    for oc, o8 in zip(cur[k], v38[k]):
        if o8['points'] != oc['points']:
            a = A.setdefault(t, [0.0, 0.0, 0.0]); a[0] += area(o8['points']); a[1] += area(oc['points']); a[2] += perim(o8['points'])
D2 = {t: (v[0] - v[1]) / v[2] for t, v in A.items() if t != 'gray'}
print('δ2（px）', {t: round(x, 4) for t, x in D2.items()}, '｜v38／現行 面積比（換框的那些）', {t: round(v[0] / v[1], 5) for t, v in A.items()})
out = {}; n_ch = 0; B = {}
for k, objs in cur.items():
    if '/IR/' not in k:
        out[k] = v38[k]; continue
    t = typ(k); new = []
    for oc, o8 in zip(objs, v38[k]):
        q = oc['points']
        if t != 'gray' and o8['points'] != oc['points']:
            q2 = shrink(o8['points'], D2[t], nd=1)
            q = q2 if q2 is not None else oc['points']
        oo = dict(oc); oo['points'] = q; new.append(oo); n_ch += int(q != oc['points'])
        if t != 'gray' and q != oc['points']:
            b = B.setdefault(t, [0.0, 0.0]); b[0] += area(q); b[1] += area(oc['points'])
    out[k] = new
print('v38b 換框', n_ch, '｜v38b／現行 面積比', {t: round(v[0] / v[1], 5) for t, v in B.items()})
assert all(out[k] == cur[k] for k in cur if '/EO/' in k)
assert all([o['label'] for o in out[k]] == [o['label'] for o in cur[k]] for k in cur)
d = up / 'v38b_v35c_irens_areacorr_colonly'; d.mkdir(exist_ok=True)
bts = json.dumps(out, ensure_ascii=False, separators=(',', ':')).encode('utf-8'); (d / 'submission.json').write_bytes(bts)
print('MD5', hashlib.md5(bts).hexdigest())
