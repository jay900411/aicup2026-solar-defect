# 本機：組 geo_v40_stage2_run.py（經 stdin 送 5090，只讀測試影像與第一步輸出；不讀標註）。
# 第二步：用第一步存的「每個偵測器配到的框的平均（未貼齊）」組合：
#   ① 每個偵測器相對主偵測器（ir_foldA 翻轉平均）的偏差：逐邊外擴量與中心位移，依成像（段 0／其他偽彩色／灰階）分開；
#   ② 各偵測器扣掉偏差後，依配到的視角數加權，和輸入框一起平均 → hyb 貼齊；
#   ③ 最後整體再對齊現行框的大小（逐邊平均外擴扣掉，依成像），避免 v26 那種放大；
#   ④ 黑區關卡（遮罩放大 8 倍、次像素）：現行、E2（只用主＋foldD_b2，應重現 v38c 的方向）、Eall（全部偵測器）。
# 輸出：<OUT>/IR_stage2.json＝{影像鍵: {'orig_h': [...], 'E2': [...], 'Eall': [...]}}、gate.json、bias.json。
import ast, pathlib
J = pathlib.Path(__file__).resolve().parent
W = pathlib.Path(__file__).resolve().parents[2]
src = (W / 'tools/geometry_v26_ir.py').read_text(encoding='utf-8')
head = src.split('OUT_DIR.mkdir(parents=True)\n')[0]
head = head.replace("OUT_DIR = ROOT/globals().get('OUT_DIR', 'runs/geometry_v26_ir'); LIMIT = globals().get('LIMIT', 0)",
                    "OUT_DIR = ROOT/'runs/geometry_v40_ir_stage2'; LIMIT = 0")
head = head.replace("if OUT_DIR.exists():\n    raise SystemExit(f'refusing to overwrite {OUT_DIR}')\n", "")
main = r'''
OUT_DIR.mkdir(parents=True, exist_ok=True)
S1 = load(ROOT/'runs/geometry_v40_ir/IR_stage1.json')
TYP = json.loads(r"""__TYP__""")
DET_ALL = [d for d in next(iter(v for v in S1.values() if v['det']))['det'] if d != 'primary']


def sides(q):
    q = np.asarray(q, np.float64); c = q.mean(0); out = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]; t = b - a; L = float(np.hypot(*t)) or 1.0
        n = np.array([t[1], -t[0]]) / L; m = (a + b) / 2
        if np.dot(m - c, n) < 0:
            n = -n
        out.append((a, b, n, m, L))
    return out


def shrink(q, ds):
    S = sides(q); lines = [(a - d * n, b - a) for (a, b, n, m, L), d in zip(S, ds)]
    pts = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-9:
            return np.asarray(q, np.float64)
        t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
        pts.append(p1 + t * d1)
    return np.asarray(pts)


def kinds(quads):
    mids = [s[3] for q in quads for s in sides(q)]
    out = []
    for q in quads:
        ks = []
        for (a, b, n, m, L) in sides(q):
            ks.append('inner' if any(np.hypot(*(mm - m)) < 0.25 * L and np.hypot(*(mm - m)) > 1e-6 for mm in mids) else 'outer')
        out.append(ks)
    return out


def offsets(ref, q):
    return [float(np.dot(sb[3] - sa[3], sa[2])) for sa, sb in zip(sides(ref), sides(q))]


# ① 偏差：每個偵測器對主偵測器（同一物件兩者都有框時）
acc = collections.defaultdict(list); cacc = collections.defaultdict(list)
KIND = {}
for k, r in S1.items():
    if not r['det']:
        continue
    t = TYP.get(pathlib.Path(k).stem, 'gray'); KIND[k] = kinds(r['inputs'])
    P = r['det']['primary']
    for d in DET_ALL:
        for i, (p, q) in enumerate(zip(P, r['det'][d])):
            if p is None or q is None:
                continue
            for o, kd in zip(offsets(p, q), KIND[k][i]):
                acc[(d, t, kd)].append(o)
            cacc[(d, t)].append(np.asarray(q, np.float64).mean(0) - np.asarray(p, np.float64).mean(0))
BIAS = {key: float(np.mean(v)) for key, v in acc.items()}
CSH = {key: np.mean(v, axis=0) for key, v in cacc.items()}
bias_out = {f'{d}|{t}|{kd}': round(v, 4) for (d, t, kd), v in BIAS.items()}
bias_out.update({f'{d}|{t}|center': [round(float(x), 4) for x in v] for (d, t), v in CSH.items()})


def ensemble(r, k, dets):
    t = TYP.get(pathlib.Path(k).stem, 'gray'); out = []
    for i, q0 in enumerate(r['inputs']):
        num = np.asarray(q0, np.float64).copy(); den = 1.0
        p = r['det']['primary'][i]
        if p is not None:
            cp = r['cnt']['primary'][i]; num += cp * np.asarray(p, np.float64); den += cp
        for d in dets:
            q = r['det'][d][i]
            if q is None:
                continue
            c = r['cnt'][d][i]
            qq = shrink(q, [BIAS.get((d, t, kd), 0.0) for kd in KIND[k][i]]) - CSH.get((d, t), np.zeros(2))
            num += c * qq; den += c
        out.append(num / den)
    return out


lut2 = lut
res = {}; t0 = time.time()
for n, (k, r) in enumerate(S1.items()):
    if not r['det']:
        res[k] = {'orig_h': [], 'E2': [], 'Eall': []}; continue
    img = cv2.imread(str(test_root/k), cv2.IMREAD_COLOR)
    if r['colored']:
        img = cv2.cvtColor(lut2.to_gray(img), cv2.COLOR_GRAY2BGR)
    e2, _ = hyb_snap(img, ensemble(r, k, ['ir_foldD_b2']))
    ea, _ = hyb_snap(img, ensemble(r, k, DET_ALL))
    res[k] = {'orig_h': r['orig_h'], 'E2': [np.asarray(q).tolist() for q in e2], 'Eall': [np.asarray(q).tolist() for q in ea]}
    if n % 100 == 0:
        print(json.dumps({'n': n, 'sec': round(time.time() - t0)}), flush=True)
# ③ 整體大小對齊現行框（逐邊平均外擴，依成像與邊的種類）
for tag in ('E2', 'Eall'):
    off = collections.defaultdict(list)
    for k, v in res.items():
        if not v['orig_h']:
            continue
        t = TYP.get(pathlib.Path(k).stem, 'gray')
        for i, (a, b) in enumerate(zip(v['orig_h'], v[tag])):
            for o, kd in zip(offsets(a, b), KIND[k][i]):
                off[(t, kd)].append(o)
    D = {key: float(np.mean(x)) for key, x in off.items()}
    bias_out.update({f'final_{tag}|{t}|{kd}': round(d, 4) for (t, kd), d in D.items()})
    for k, v in res.items():
        if not v['orig_h']:
            continue
        t = TYP.get(pathlib.Path(k).stem, 'gray')
        v[tag + 'c'] = [np.round(shrink(q, [D.get((t, kd), 0.0) for kd in KIND[k][i]]), 3).tolist() for i, q in enumerate(v[tag])]
# ④ 黑區關卡
F = 8; G = {}
for k, v in res.items():
    if not v['orig_h']:
        continue
    im = cv2.imread(str(test_root/k), cv2.IMREAD_COLOR)
    nb = (im.max(axis=2) > 16).astype(np.uint8); nb = cv2.morphologyEx(nb, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    nb8 = cv2.resize(nb, (nb.shape[1] * F, nb.shape[0] * F), interpolation=cv2.INTER_NEAREST); nbs = int(nb8.sum())
    t = TYP.get(pathlib.Path(k).stem, 'gray')
    for tag in ('orig_h', 'E2c', 'Eallc'):
        m = np.zeros_like(nb8)
        cv2.fillPoly(m, [np.round(np.asarray(p, np.float64) * F * 8).astype(np.int32) for p in v[tag]], 1, lineType=cv2.LINE_8, shift=3)
        a = G.setdefault(f'{t}|{tag}', [0, 0, 0, 0]); a[0] += int(m.sum()); a[1] += int((m & (1 - nb8)).sum()); a[2] += nbs; a[3] += int((nb8 & (1 - m)).sum())
gate = {key: {'spill_frac': round(a[1] / max(a[0], 1), 6), 'uncovered_frac': round(a[3] / max(a[2], 1), 6), 'box_area': a[0]} for key, a in G.items()}
(OUT_DIR/'IR_stage2.json').write_text(json.dumps({k: {'orig_h': v['orig_h'], 'E2c': v.get('E2c', []), 'Eallc': v.get('Eallc', [])} for k, v in res.items()}), encoding='utf-8')
(OUT_DIR/'gate.json').write_text(json.dumps(gate, indent=1), encoding='utf-8'); (OUT_DIR/'bias.json').write_text(json.dumps(bias_out, indent=1), encoding='utf-8')
print('GEO40S2 ' + json.dumps({'gate': gate, 'sec': round(time.time() - t0)}), flush=True)
'''
W2 = pathlib.Path(__file__).resolve().parents[2]
import json  # noqa: E402
segs = json.loads((W2 / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
typ = {pathlib.Path(f).stem: ('seg0' if s['seg'] == 0 else ('color' if s['colored'] else 'gray')) for s in segs for f in s['frames']}
prog = head + main.replace('__TYP__', json.dumps(typ))
ast.parse(prog)
assert '<HOST_ACCOUNT>' not in prog
(J / 'geo_v40_stage2_run.py').write_text(prog, encoding='utf-8')
print('ok', len(prog))
