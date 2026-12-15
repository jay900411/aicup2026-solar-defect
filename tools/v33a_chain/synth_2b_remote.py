# 經 stdin 送到 5090（臂 2b，登記見 experiments.md）：在臂 2 形狀合成上一次只動一個因子。
# 2b-i：和臂 2 同一份合成（同亂數種子、同影格、同挑法），只把負例圓團的 σ 從 U(0.5,1.8)·格/1.5 改成 U(0.5,1.0)·格/1.5（上限 1.2 格 → 0.67 格）。
# 2b-ii：2b-i 再加「成對」樣本（另一組亂數）：同一組大片柔和亮區參數畫在兩片正常板上——負例只有亮區；正例同亮區、裡面多一格銳利方塊
#        （1～3 格，20% 改成子串長條），其中一半在方塊外圍加一圈斷斷續續的暗框。亮區本身不帶標籤。
# 背景＝G02、G03、G04 以外航次的正常板。每筆做原路徑與 s61 段 0 路徑兩版（逐列對齊）。合併到 C: 暫存：merged2bi_*、merged2bii_*。
# stdout 一行 SYNTH2B <json>（含預覽圖）。
import base64, csv, json, math, pathlib, random, sys, tempfile, time
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
sys.path.insert(0, str(ROOT / 'code_releases' / 'hardneg-fb291de' / 'src'))
from spkit.data.crops import ordered_quad, warp_module, context_crop, frame_scale, relative_temperature
from spkit.data.ironbow import IronbowLUT, render_he_pseudocolor
from spkit.data.labelme import load_train_gt
from spkit.data.splits import load_groups
t0 = time.time()
OUT = pathlib.Path(tempfile.gettempdir()) / 'aicup_synth'
OUT.mkdir(parents=True, exist_ok=True)
tr = ROOT / 'data/train/9_16_train_set/train'
gt = load_train_gt(str(tr), modalities=('IR',))
groups = load_groups(str(ROOT / 'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
lut = IronbowLUT.load(str(ROOT / 'data/derived/ironbow_lut.json'), fast=True); lut.mode = 'nearest'
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
frames = [k for k in sorted(gt) if groups.get(stem(k)) not in ('G02', 'G03', 'G04') and groups.get(stem(k))]
TYPES = ['pos_substring', 'pos_cells', 'neg_blob', 'neg_streak']
SC = 4


def box(o):
    return ordered_quad(cv2.boxPoints(cv2.minAreaRect(np.array(o['points'], np.float32))).astype(np.float32))


def canon_M(q):
    d01, d12 = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1])
    dst = q if d01 >= d12 else np.roll(q, -1, axis=0)
    src = np.float32([[0, 0], [100 * SC, 0], [100 * SC, 60 * SC], [0, 60 * SC]])
    return cv2.getPerspectiveTransform(src, dst.astype(np.float32)), min(d01, d12)


def add_pattern(img, q, kind, rng):  # 臂 2 原樣，只改 neg_blob 的 σ 上限
    H, W = img.shape
    mask = np.zeros((H, W), np.float32); cv2.fillPoly(mask, [np.round(q).astype(np.int32)], 1.0)
    M, short = canon_M(q); cell = short / 6.0
    if kind.startswith('pos'):
        can = np.zeros((60 * SC, 100 * SC), np.float32)
        if kind == 'pos_substring':
            y0 = 20 * rng.randrange(3); can[y0 * SC:(y0 + 20) * SC, :] = 1.0
        else:
            n = rng.randint(1, 3); horiz = rng.random() < 0.5
            cx, cy = rng.randrange(10 - (n - 1 if horiz else 0)), rng.randrange(6 - (0 if horiz else n - 1))
            for i in range(n):
                x, y = (cx + i, cy) if horiz else (cx, cy + i)
                can[y * 10 * SC:(y + 1) * 10 * SC, x * 10 * SC:(x + 1) * 10 * SC] = 1.0
        can = cv2.GaussianBlur(can, (0, 0), 1.5 * SC)
        pat = cv2.warpPerspective(can, M, (W, H), flags=cv2.INTER_LINEAR)
    else:
        u, v = rng.uniform(10, 90) * SC, rng.uniform(8, 52) * SC
        c = cv2.perspectiveTransform(np.float32([[[u, v]]]), M)[0, 0]
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); dx, dy = xx - c[0], yy - c[1]
        if kind == 'neg_blob':
            s = rng.uniform(0.5, 1.0) * cell / 1.5; pat = np.exp(-(dx ** 2 + dy ** 2) / (2 * s * s))
        else:
            a = rng.uniform(0, math.pi); sa, sb = rng.uniform(1.0, 2.0) * cell, rng.uniform(0.25, 0.5) * cell
            r1 = dx * math.cos(a) + dy * math.sin(a); r2 = -dx * math.sin(a) + dy * math.cos(a)
            pat = np.exp(-(r1 ** 2 / (2 * sa * sa) + r2 ** 2 / (2 * sb * sb)))
    pat = pat * mask
    return np.clip(img + rng.uniform(15, 60) * pat, 0, 255)


def region_params(rng):
    if rng.random() < 0.5:
        return {'type': 'blob', 'cx': rng.uniform(25, 75), 'cy': rng.uniform(15, 45), 'sx': rng.uniform(20, 45), 'sy': rng.uniform(12, 30), 'A': rng.uniform(15, 45)}
    return {'type': 'end', 'left': rng.random() < 0.5, 'L': rng.uniform(25, 55), 'w': rng.uniform(2, 6), 'A': rng.uniform(15, 45)}


YY, XX = np.mgrid[0:60 * SC, 0:100 * SC].astype(np.float32) / SC  # 正則座標（格寬 10）


def region_canvas(rp):
    if rp['type'] == 'blob':
        return np.exp(-((XX - rp['cx']) ** 2 / (2 * rp['sx'] ** 2) + (YY - rp['cy']) ** 2 / (2 * rp['sy'] ** 2))).astype(np.float32)
    x = XX if rp['left'] else (100 - XX)
    return (1.0 / (1.0 + np.exp((x - rp['L']) / rp['w']))).astype(np.float32)


def inner_canvas(reg, rng):  # 銳利方塊（1～3 格，20% 子串），中心落在亮區 ≥0.5 處；一半加斷續暗框
    sq = np.zeros_like(reg)
    if rng.random() < 0.2:
        y0 = 20 * rng.randrange(3); sq[y0 * SC:(y0 + 20) * SC, :] = 1.0
    else:
        n = rng.randint(1, 3); horiz = rng.random() < 0.5
        ok = [(x, y) for x in range(10 - (n - 1 if horiz else 0)) for y in range(6 - (0 if horiz else n - 1))
              if reg[int((y * 10 + 5) * SC), int((x * 10 + 5) * SC)] >= 0.5]
        if not ok:
            ok = [(x, y) for x in range(10 - (n - 1 if horiz else 0)) for y in range(6 - (0 if horiz else n - 1))]
        cx, cy = rng.choice(ok)
        for i in range(n):
            x, y = (cx + i, cy) if horiz else (cx, cy + i)
            sq[y * 10 * SC:(y + 1) * 10 * SC, x * 10 * SC:(x + 1) * 10 * SC] = 1.0
    ring = np.zeros_like(reg); dark = rng.random() < 0.5
    if dark:
        th = int(round(rng.uniform(1.5, 2.5) * SC))
        dil = cv2.dilate(sq, np.ones((2 * th + 1, 2 * th + 1), np.uint8))
        ring = np.clip(dil - sq, 0, 1)
        seg = (np.random.default_rng(rng.randrange(1 << 30)).random((60 * SC // 8 + 1, 100 * SC // 8 + 1)) < rng.uniform(0.6, 0.9)).astype(np.float32)
        ring = ring * cv2.resize(seg, (100 * SC, 60 * SC), interpolation=cv2.INTER_NEAREST)
    return cv2.GaussianBlur(sq, (0, 0), 1.5 * SC), cv2.GaussianBlur(ring, (0, 0), 0.8 * SC), dark


def add_region(img, q, rp, inner, rng):
    H, W = img.shape
    mask = np.zeros((H, W), np.float32); cv2.fillPoly(mask, [np.round(q).astype(np.int32)], 1.0)
    M, _ = canon_M(q)
    reg = region_canvas(rp)
    tot = rp['A'] * reg
    dark = False
    if inner:
        sq, ring, dark = inner_canvas(reg, rng)
        tot = tot + rng.uniform(12, 40) * sq - rng.uniform(10, 30) * ring
    pat = cv2.warpPerspective(tot, M, (W, H), flags=cv2.INTER_LINEAR) * mask
    return np.clip(img + pat, 0, 255), dark


def render(G, objs):
    quads = [box(o) for o in objs]
    s = frame_scale(quads, 61.0)
    G1 = cv2.resize(G, (max(1, int(round(G.shape[1] * s))), max(1, int(round(G.shape[0] * s)))), interpolation=cv2.INTER_AREA) if s < 1.0 else G
    return quads, G1.shape[1] / G.shape[1], G1.shape[0] / G.shape[0], lut.to_gray(render_he_pseudocolor(G1, lut.palette, 95, 4))


def emit(nat, s61, rows_nat, rows_61, i, G, G61, q, sx, sy, k, j, kind, frame_prefix):
    q1 = q * np.array([sx, sy], np.float32)
    nat[i, 0] = warp_module(G, q, 80, 128); nat[i, 1] = context_crop(G, q, 80, 128)[0]
    s61[i, 0] = warp_module(G61, q1, 80, 128); s61[i, 1] = context_crop(G61, q1, 80, 128)[0]
    lab = 'hotspot' if kind.startswith('pos') else 'solar_panel'
    for rows, gg, qq in ((rows_nat, G, q), (rows_61, G61, q1)):
        rt, rp_, rm = relative_temperature(gg, qq)
        rows.append({'idx': i, 'key': f'synth/{stem(k)}/{j}/{kind}', 'frame': f'{frame_prefix}{i}', 'group': 'EXT', 'obj': 0, 'label': lab, 'cat': '',
                     'eo_crack_count': 0, 'rel_mean': f'{rt:.2f}', 'rel_p95': f'{rp_:.2f}', 'intra_max': f'{rm:.2f}', 'quad': ''})


def cands(objs, need):
    c = [j for j, o in enumerate(objs) if o['label'] == 'solar_panel']
    c = [j for j in c if min(np.linalg.norm(box(objs[j])[1] - box(objs[j])[0]), np.linalg.norm(box(objs[j])[2] - box(objs[j])[1])) >= 12]
    return c if len(c) >= need else None


# 基本合成（臂 2 的流程與亂數，只改圓團 σ）
rng = random.Random(20261126)
NB = 1500 * 4
natB = np.lib.format.open_memmap(str(OUT / 'synth2b_base_native.npy'), mode='w+', dtype=np.uint8, shape=(NB, 2, 128, 80))
s61B = np.lib.format.open_memmap(str(OUT / 'synth2b_base_s61.npy'), mode='w+', dtype=np.uint8, shape=(NB, 2, 128, 80))
rnB, r6B = [], []
i = 0; fi = 0; order = frames[:]; rng.shuffle(order)
while fi < 1500:
    k = order[fi % len(order)]; fi += 1
    objs = gt[k]; cand = cands(objs, 4)
    if cand is None:
        continue
    pick = rng.sample(cand, 4); kinds = TYPES[:]; rng.shuffle(kinds)
    g0 = cv2.imread(str(tr / 'IR' / 'image' / pathlib.Path(k).name), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    for j, kind in zip(pick, kinds):
        g0 = add_pattern(g0, box(objs[j]), kind, rng)
    G = g0.astype(np.uint8); quads, sx, sy, G61 = render(G, objs)
    for j, kind in zip(pick, kinds):
        emit(natB, s61B, rnB, r6B, i, G, G61, quads[j], sx, sy, k, j, kind, 'synth_'); i += 1
natB.flush(); s61B.flush(); nB = i
print('base', nB, round(time.time() - t0), 's', file=sys.stderr, flush=True)
# 成對合成
rng2 = random.Random(20261127)
NP = 1500 * 2
natP = np.lib.format.open_memmap(str(OUT / 'synth2b_pair_native.npy'), mode='w+', dtype=np.uint8, shape=(NP, 2, 128, 80))
s61P = np.lib.format.open_memmap(str(OUT / 'synth2b_pair_s61.npy'), mode='w+', dtype=np.uint8, shape=(NP, 2, 128, 80))
rnP, r6P = [], []
i = 0; fi = 0; order2 = frames[:]; rng2.shuffle(order2); n_dark = 0
while fi < 1500:
    k = order2[fi % len(order2)]; fi += 1
    objs = gt[k]; cand = cands(objs, 2)
    if cand is None:
        continue
    jn, jp = rng2.sample(cand, 2); rp = region_params(rng2)
    g0 = cv2.imread(str(tr / 'IR' / 'image' / pathlib.Path(k).name), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    g0, _ = add_region(g0, box(objs[jn]), rp, False, rng2)
    g0, dk = add_region(g0, box(objs[jp]), rp, True, rng2); n_dark += dk
    G = g0.astype(np.uint8); quads, sx, sy, G61 = render(G, objs)
    emit(natP, s61P, rnP, r6P, i, G, G61, quads[jn], sx, sy, k, jn, 'neg_region', 'synthp_'); i += 1
    emit(natP, s61P, rnP, r6P, i, G, G61, quads[jp], sx, sy, k, jp, 'pos_region_cell_dark' if dk else 'pos_region_cell', 'synthp_'); i += 1
natP.flush(); s61P.flush(); nP = i
print('pair', nP, 'dark', n_dark, round(time.time() - t0), 's', file=sys.stderr, flush=True)


def merge(src_dir, parts, name):
    d = OUT / name; d.mkdir(exist_ok=True)
    src = np.load(str(src_dir / 'crops_IR.npy'), mmap_mode='r'); n0 = len(src)
    tot = n0 + sum(n for _, _, n in parts)
    out = np.lib.format.open_memmap(str(d / 'crops_IR.npy'), mode='w+', dtype=np.uint8, shape=(tot,) + src.shape[1:])
    for a in range(0, n0, 4000):
        b = min(a + 4000, n0); out[a:b] = src[a:b]
    rows = list(csv.DictReader(open(src_dir / 'manifest_IR.csv', encoding='utf-8')))
    assert [int(r['idx']) for r in rows] == list(range(n0)), 'source manifest idx not 0..n-1'
    fields = list(rows[0].keys()); off = n0
    with open(d / 'manifest_IR.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
        for arr, srows, n in parts:
            out[off:off + n] = arr[:n]
            for r in srows[:n]:
                rr = dict(r); rr['idx'] = off + int(r['idx']); w.writerow({c: rr.get(c, '') for c in fields})
            off += n
    out.flush()
    assert off == tot
    return str(d), tot


paths = {}
for var, parts_n, parts_6 in (('2bi', [(natB, rnB, nB)], [(s61B, r6B, nB)]), ('2bii', [(natB, rnB, nB), (natP, rnP, nP)], [(s61B, r6B, nB), (s61P, r6P, nP)])):
    paths[var] = {'native': merge(ROOT / 'data/derived/crops_rect', parts_n, f'merged{var}_native'),
                  'sim': merge(ROOT / 'data/derived/crops_rect_simhe_s61', parts_6, f'merged{var}_s61')}
# 預覽：各型原路徑與 s61 各 6 張；真資料 s61：G03 熱點、G04 熱點、G10 被標正常亮斑
real = np.load(str(ROOT / 'data/derived/crops_rect_simhe_s61' / 'crops_IR.npy'), mmap_mode='r')
man = list(csv.DictReader(open(ROOT / 'data/derived/crops_rect_simhe_s61' / 'manifest_IR.csv', encoding='utf-8')))
S1 = json.loads((ROOT / 'code_releases' / 'vlmhn-5bd76ec' / 'v3b_stage1_out.json').read_text(encoding='utf-8'))
spot = {(r[2], int(r[3])) for r in S1['train'] if r[1] == 'normal' and r[5] >= 0 and r[0] == 'G10'}
prng = random.Random(7)
g03 = [int(r['idx']) for r in man if r['group'] == 'G03' and r['label'] == 'hotspot' and int(r['obj']) % 2 == 0]
g04 = [int(r['idx']) for r in man if r['group'] == 'G04' and r['label'] == 'hotspot' and int(r['obj']) % 2 == 0]
g10 = [int(r['idx']) for r in man if int(r['obj']) % 2 == 0 and (r['key'], int(r['obj']) // 2) in spot]


def tile(a, txt):
    t = cv2.cvtColor(cv2.resize(np.asarray(a), (100, 160), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    cv2.rectangle(t, (0, 0), (100, 12), (0, 0, 0), -1)
    cv2.putText(t, txt, (2, 9), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, cv2.LINE_AA)
    return t


rows_out = []
for kind in ('neg_region', 'pos_region_cell', 'pos_region_cell_dark'):
    ids = [r['idx'] for r in r6P if r['key'].endswith('/' + kind)][:6]
    rows_out.append((f'NEW {kind} native (pairs: same region params, only inner square differs)', [tile(natP[x, 0], kind[:16]) for x in ids]))
    rows_out.append((f'NEW {kind} s61 (seg-0 sim)', [tile(s61P[x, 0], kind[:16]) for x in ids]))
for kind in TYPES:
    ids = [r['idx'] for r in r6B if r['key'].endswith('/' + kind)][:6]
    rows_out.append((f'base {kind} s61' + (' (sigma capped 0.67 cell)' if kind == 'neg_blob' else ''), [tile(s61B[x, 0], kind[:12]) for x in ids]))
rows_out.append(('REAL G03 official HOT (s61)', [tile(real[x, 0], 'G03 hot') for x in prng.sample(g03, 6)]))
rows_out.append(('REAL G04 official HOT (s61)', [tile(real[x, 0], 'G04 hot') for x in prng.sample(g04, 6)]))
rows_out.append(('REAL G10 labelled-normal bright spot (s61)', [tile(real[x, 0], 'G10 spot') for x in prng.sample(g10, 6)]))
blocks = []
for title, ts in rows_out:
    hdr = np.zeros((18, 6 * 104, 3), np.uint8); cv2.putText(hdr, title, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    line = []
    for t in ts:
        line += [t, np.full((160, 4, 3), 40, np.uint8)]
    blocks += [hdr, np.concatenate(line, 1)]
img = np.concatenate(blocks, 0)
ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 92])
print('SYNTH2B ' + json.dumps({'n_base': nB, 'n_base_pos': sum(r['label'] == 'hotspot' for r in r6B), 'n_pair': nP, 'n_dark': n_dark, 'paths': paths,
                               'seconds': time.time() - t0, 'sheet': base64.b64encode(buf.tobytes()).decode()}))
