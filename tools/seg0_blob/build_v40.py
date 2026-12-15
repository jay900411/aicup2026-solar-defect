# 本機：v40 系列＝以 v39a（最終檔候選：v35d 標籤＋v38c 段 0 框）為底，IR 框換成第二步的組合框（照 build_v26.py 的對回與安全規則）。
# 用法：build_v40.py <stage2 本機 JSON> <組合鍵 E2c|Eallc> <成像 seg0|seg0,color|seg0,color,gray> <輸出名>
#   對回：v17_geoEO 的 IR 框 ↔ 第二步的 orig_h（逐物件、角點距離和 ≤0.3 才算同一條流程）；v39a 的物件用 v35c 的座標找回 v17 的序號。
#   換框條件：新框面積比 0.8～1.25、和現行框 IoU ≥0.8，否則保留 v39a 的框。只換指定成像的影像。
import hashlib, importlib.util, json, math, pathlib, subprocess, sys
geo_p, key, types, name = sys.argv[1], sys.argv[2], set(sys.argv[3].split(',')), sys.argv[4]
import os
T = pathlib.Path(os.environ['AICUP_WORK']); up = pathlib.Path.home() / 'Downloads/aicup_upload'
W = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('b26h', T / 'v20/build_v26.py')
L = lambda n: json.loads((up / n / 'submission.json').read_bytes().decode('utf-8'))  # noqa: E731
base, c35, v17 = L('v39a_v35d_plus_v38c_seg0boxes'), L('v35c_v34k_plus_rest103'), L('v17_geoEO')
geo = json.loads(pathlib.Path(geo_p).read_text(encoding='utf-8'))
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
typ = {stem(f): ('seg0' if s['seg'] == 0 else ('color' if s['colored'] else 'gray')) for s in segs for f in s['frames']}


def align(ref, q):
    best, bq = None, q
    for qq in (q, q[::-1]):
        for s in range(4):
            r = qq[s:] + qq[:s]; d = sum(math.hypot(r[t][0] - ref[t][0], r[t][1] - ref[t][1]) for t in range(4))
            if best is None or d < best:
                best, bq = d, r
    return bq, best


def area(P):
    return 0.5 * sum(P[i][0] * P[(i + 1) % len(P)][1] - P[(i + 1) % len(P)][0] * P[i][1] for i in range(len(P)))


def clip(S, C):  # Sutherland–Hodgman（同 build_v26.py）
    out = S
    for i in range(len(C)):
        a1, a2 = C[i], C[(i + 1) % len(C)]
        inp, out = out, []
        if not inp:
            break
        side = lambda p: (a2[0] - a1[0]) * (p[1] - a1[1]) - (a2[1] - a1[1]) * (p[0] - a1[0])  # noqa: E731
        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]
            sp, sq = side(p), side(q)
            if sq >= 0:
                if sp < 0:
                    t = sp / (sp - sq); out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
                out.append(q)
            elif sp >= 0:
                t = sp / (sp - sq); out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def ccw(P):
    P = [tuple(map(float, q)) for q in P]
    return P if area(P) >= 0 else P[::-1]


def iou(A, B):
    A, B = ccw(A), ccw(B)
    inter = abs(area(clip(A, B))) if len(A) >= 3 and len(B) >= 3 else 0.0
    u = abs(area(A)) + abs(area(B)) - inter
    return inter / u if u > 0 else 0.0


out = {}; moved = kept = 0
for k, objs in base.items():
    if '/IR/' not in k or typ.get(stem(k)) not in types:
        out[k] = objs; continue
    g = geo[k]; v = v17[k]
    assert len(v) == len(g['orig_h']) == len(g[key]), k
    same = {i for i, o in enumerate(v) if align(o['points'], g['orig_h'][i])[1] <= 0.3}
    idx = {}
    for i, o in enumerate(v):
        idx.setdefault(json.dumps(o['points']), i)
    new = []
    for ob, oc in zip(objs, c35[k]):
        i = idx[json.dumps(oc['points'])]; q = ob['points']
        if i in same:
            qq, _ = align(oc['points'], [list(map(float, p)) for p in g[key][i]]); qq = [[round(x, 1), round(y, 1)] for x, y in qq]
            r = abs(area(qq)) / max(abs(area(oc['points'])), 1e-9)
            if 0.8 <= r <= 1.25 and iou(oc['points'], qq) >= 0.8:
                q = qq
        moved += q != ob['points']; kept += q == ob['points']
        o2 = dict(ob); o2['points'] = q; new.append(o2)
    out[k] = new
assert all([o['label'] for o in out[k]] == [o['label'] for o in base[k]] for k in base)
d = up / name; d.mkdir(exist_ok=True)
b = json.dumps(out, ensure_ascii=False, separators=(',', ':')).encode('utf-8'); (d / 'submission.json').write_bytes(b)
kit = T / 'kit'
r = subprocess.run([sys.executable, '-I', str(kit / 'make_submission.py'), '--check', str(d / 'submission.json'), '--test-images', str(kit / 'test_images.csv')], capture_output=True, text=True)
print(json.dumps({'name': name, 'moved_vs_v39a': moved, 'kept': kept, 'md5': hashlib.md5(b).hexdigest(), 'check': (r.stdout.strip().splitlines() or [''])[0]}, ensure_ascii=False))
