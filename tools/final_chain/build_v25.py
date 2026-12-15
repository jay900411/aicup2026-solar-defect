# v25（11/23）＝ f1 ＋ EO 框換成 geometry_v25 的 ms_glob/hyb（物件、標籤、成因都不動，只換座標；角點順序對齊原框、取 1 位小數）
#        ＋ 段 3 裂縫模組的另一張 test_471:20 改成裂縫（成因沿用同模組 test_420:20 的那句）。純 Python，只用自家提交檔與自家框。
# 核對：f1／v17_geoEO 的 MD5；v17_geoEO 的 EO 框＝geometry_v25 的 ens2flip/hyb（重現）；IR 部分和 f1 逐字相同；EO 物件數與標籤只差那 1 個裂縫；
#       新框面積比 0.8–1.25、和舊框 IoU ≥0.8；（標籤、成因）組合沒有被拿光；官方格式檢查。
import argparse, collections, hashlib, json, math, pathlib, subprocess, sys
ap = argparse.ArgumentParser(); ap.add_argument('--geo', required=True); ap.add_argument('--out', default=''); a = ap.parse_args()
T = pathlib.Path(__import__('os').environ['AICUP_WORK']); up = pathlib.Path(__import__('os').environ.get('AICUP_UPLOAD') or pathlib.Path.home() / 'Downloads/aicup_upload')
b1 = (T/'final/f1_bundle/submission.json').read_bytes(); assert hashlib.md5(b1).hexdigest() == '2edfe9e57b0aecedb667ff434430ccfa'
b17 = (up/'v17_geoEO/submission.json').read_bytes(); assert hashlib.md5(b17).hexdigest() == '993a193efdaebf443183b94a7eef814a'
f1 = json.loads(b1.decode('utf-8')); v17 = json.loads(b17.decode('utf-8'))
geo = json.loads(pathlib.Path(a.geo).read_text(encoding='utf-8'))


def align(ref, q):
    best, bq = None, q
    for qq in (q, q[::-1]):
        for s in range(4):
            r = qq[s:] + qq[:s]
            d = sum(math.hypot(r[t][0] - ref[t][0], r[t][1] - ref[t][1]) for t in range(4))
            if best is None or d < best:
                best, bq = d, r
    return bq, best


def area(P):
    return 0.5 * sum(P[i][0] * P[(i + 1) % len(P)][1] - P[(i + 1) % len(P)][0] * P[i][1] for i in range(len(P)))


def clip(S, C):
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


CRACK_KEY, CRACK_V17_IDX, REF_KEY, REF_IDX = 'test/EO/image/test_471.jpg', 20, 'test/EO/image/test_420.jpg', 20
new = {}; st = collections.Counter(); ious = []; repro_max = 0.0
for k, objs in f1.items():
    if '/EO/' not in k:
        new[k] = objs; continue
    g = geo[k]; v = v17[k]
    assert len(v) == len(g['ens2flip/hyb']) == len(g['ms_glob/hyb']), k
    same = set()
    for i, o in enumerate(v):
        _, d = align(o['points'], g['ens2flip/hyb'][i])
        if d <= 0.3:
            same.add(i); repro_max = max(repro_max, d)
        else:
            st['kept_not_same_pipeline'] += 1
    idx = {}
    for i, o in enumerate(v):
        idx.setdefault(json.dumps(o['points']), i)
    out = []
    for o in objs:
        i = idx[json.dumps(o['points'])]
        if i in same:
            q, _ = align(o['points'], [list(map(float, p)) for p in g['ms_glob/hyb'][i]])
            q = [[round(x, 1), round(y, 1)] for x, y in q]
        else:
            q = o['points']
        r = abs(area(q)) / max(abs(area(o['points'])), 1e-9)
        u = iou(o['points'], q)
        if not (0.8 <= r <= 1.25 and u >= 0.8):
            q = o['points']; u = 1.0; st['kept_out_of_range'] += 1
        ious.append(u)
        o2 = dict(o); o2['points'] = q
        if k == CRACK_KEY and i == CRACK_V17_IDX:
            assert o['label'] == 'solar_panel', o
            ref = [x for x in f1[REF_KEY] if json.dumps(x['points']) == json.dumps(v17[REF_KEY][REF_IDX]['points'])][0]
            assert ref['label'] == 'crack'
            o2 = {'label': 'crack', 'points': q, 'reason': ref['reason']}; st['crack_added'] += 1
        st['eo_objects'] += 1; st['moved'] += q != o['points']
        out.append(o2)
    new[k] = out
assert st['crack_added'] == 1
for k in f1:
    assert len(new[k]) == len(f1[k])
    if '/IR/' in k:
        assert new[k] == f1[k]
cb = collections.Counter((o['label'], o.get('reason', '')) for vv in f1.values() for o in vv if o['label'] != 'solar_panel')
cn = collections.Counter((o['label'], o.get('reason', '')) for vv in new.values() for o in vv if o['label'] != 'solar_panel')
assert not [c for c in cb if cn[c] == 0]
lab = lambda s: collections.Counter(o['label'] for vv in s.values() for o in vv)  # noqa: E731
ious.sort()
print(json.dumps({'eo_objects': st['eo_objects'], 'moved': st['moved'], 'kept_not_same_pipeline': st['kept_not_same_pipeline'], 'kept_out_of_range': st['kept_out_of_range'], 'crack_added': st['crack_added'], 'repro_max_corner_sum': round(repro_max, 3),
                  'iou_new_vs_old': {'p01': round(ious[len(ious) // 100], 4), 'p10': round(ious[len(ious) // 10], 4), 'median': round(ious[len(ious) // 2], 4)},
                  'labels_f1': dict(lab(f1)), 'labels_new': dict(lab(new))}, ensure_ascii=False))
if a.out:
    p = pathlib.Path(a.out); assert not p.exists(), f'refusing to overwrite {p}'
    p.parent.mkdir(parents=True, exist_ok=True)
    staged = p.with_suffix('.staged.json'); staged.write_bytes(json.dumps(new, ensure_ascii=False, allow_nan=False).encode('utf-8'))
    kit = T/'kit'
    chk = subprocess.run([sys.executable, '-I', str(kit/'make_submission.py'), '--check', str(staged), '--test-images', str(kit/'test_images.csv')],
                         capture_output=True, text=True)
    if chk.returncode != 0:
        staged.unlink(); raise SystemExit('official check failed\n' + chk.stdout[-2000:] + chk.stderr[-2000:])
    staged.rename(p)
    data = p.read_bytes()
    print(json.dumps({'out': str(p), 'bytes': len(data), 'md5': hashlib.md5(data).hexdigest(), 'official_check': chk.stdout.strip()[-200:]}, ensure_ascii=False))
