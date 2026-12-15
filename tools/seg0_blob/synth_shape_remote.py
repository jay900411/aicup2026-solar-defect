# （repo 版 11/29）輸出位置改成資料根目錄 ROOT/runs/synth_keep/aicup_synth；原執行寫到該帳號的 C: 暫存，5090 規定 C: 只放 .ssh/.conda。
# 經 stdin 送到 5090（11/26 14:01 登記）：臂 2 形狀合成。背景＝G02、G03、G04 以外航次的正常板（原灰階影格）。
# 正例：子串長條（模組長軸、三分之一寬）、一到三格方塊（6×10 格）；負例：圓形亮團、方向隨機的圓滑長條反光。兩類增量同分布（峰值 +15～+60）。
# 每筆做原路徑與 s61 段 0 路徑兩版（逐列對齊），和 crops_rect／crops_rect_simhe_s61 合併到 C: 暫存。stdout 一行 SYNTH <json>（含預覽圖）。
import base64, csv, json, math, os, pathlib, random, sys, tempfile, time
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
sys.path.insert(0, str(ROOT / 'code_releases' / 'hardneg-fb291de' / 'src'))
from spkit.data.crops import ordered_quad, warp_module, context_crop, frame_scale, relative_temperature
from spkit.data.ironbow import IronbowLUT, render_he_pseudocolor
from spkit.data.labelme import load_train_gt
from spkit.data.splits import load_groups
t0 = time.time()
rng = random.Random(20261126); nrng = np.random.default_rng(20261126)
N_FRAMES = 1500
OUT = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
OUT.mkdir(parents=True, exist_ok=True)
tr = ROOT / 'data/train/9_16_train_set/train'
gt = load_train_gt(str(tr), modalities=('IR',))
groups = load_groups(str(ROOT / 'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
lut = IronbowLUT.load(str(ROOT / 'data/derived/ironbow_lut.json'), fast=True); lut.mode = 'nearest'
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
frames = [k for k in sorted(gt) if groups.get(stem(k)) not in ('G02', 'G03', 'G04') and groups.get(stem(k))]
print('candidate frames', len(frames), file=sys.stderr, flush=True)
TYPES = ['pos_substring', 'pos_cells', 'neg_blob', 'neg_streak']
SC = 4  # 正則座標的超取樣倍率


def box(o):
    return ordered_quad(cv2.boxPoints(cv2.minAreaRect(np.array(o['points'], np.float32))).astype(np.float32))


def canon_M(q):  # 正則座標（x＝長軸 100、y＝短軸 60，每格 10）→ 影像
    d01, d12 = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1])
    dst = q if d01 >= d12 else np.roll(q, -1, axis=0)
    src = np.float32([[0, 0], [100 * SC, 0], [100 * SC, 60 * SC], [0, 60 * SC]])
    return cv2.getPerspectiveTransform(src, dst.astype(np.float32)), min(d01, d12)


def add_pattern(img, q, kind):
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
            s = rng.uniform(0.5, 1.8) * cell / 1.5; pat = np.exp(-(dx ** 2 + dy ** 2) / (2 * s * s))
        else:
            a = rng.uniform(0, math.pi); sa, sb = rng.uniform(1.0, 2.0) * cell, rng.uniform(0.25, 0.5) * cell
            r1 = dx * math.cos(a) + dy * math.sin(a); r2 = -dx * math.sin(a) + dy * math.cos(a)
            pat = np.exp(-(r1 ** 2 / (2 * sa * sa) + r2 ** 2 / (2 * sb * sb)))
    pat = pat * mask
    return np.clip(img + rng.uniform(15, 60) * pat, 0, 255)


N = N_FRAMES * 4
nat = np.lib.format.open_memmap(str(OUT / 'synth_native.npy'), mode='w+', dtype=np.uint8, shape=(N, 2, 128, 80))
s61 = np.lib.format.open_memmap(str(OUT / 'synth_s61.npy'), mode='w+', dtype=np.uint8, shape=(N, 2, 128, 80))
rows_nat, rows_61 = [], []
i = 0; fi = 0; order = frames[:]; rng.shuffle(order)
while fi < N_FRAMES:
    k = order[fi % len(order)]; fi += 1
    objs = gt[k]
    cand = [j for j, o in enumerate(objs) if o['label'] == 'solar_panel']
    cand = [j for j in cand if min(np.linalg.norm(box(objs[j])[1] - box(objs[j])[0]), np.linalg.norm(box(objs[j])[2] - box(objs[j])[1])) >= 12]
    if len(cand) < 4:
        continue
    pick = rng.sample(cand, 4); kinds = TYPES[:]; rng.shuffle(kinds)
    g0 = cv2.imread(str(tr / 'IR' / 'image' / pathlib.Path(k).name), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    for j, kind in zip(pick, kinds):
        g0 = add_pattern(g0, box(objs[j]), kind)
    G = g0.astype(np.uint8)
    quads = [box(o) for o in objs]
    s = frame_scale(quads, 61.0)
    G1 = cv2.resize(G, (max(1, int(round(G.shape[1] * s))), max(1, int(round(G.shape[0] * s)))), interpolation=cv2.INTER_AREA) if s < 1.0 else G
    sx, sy = G1.shape[1] / G.shape[1], G1.shape[0] / G.shape[0]
    G61 = lut.to_gray(render_he_pseudocolor(G1, lut.palette, 95, 4))
    for j, kind in zip(pick, kinds):
        q = quads[j]; q1 = q * np.array([sx, sy], np.float32)
        nat[i, 0] = warp_module(G, q, 80, 128); nat[i, 1] = context_crop(G, q, 80, 128)[0]
        s61[i, 0] = warp_module(G61, q1, 80, 128); s61[i, 1] = context_crop(G61, q1, 80, 128)[0]
        lab = 'hotspot' if kind.startswith('pos') else 'solar_panel'
        for rows, gg, qq in ((rows_nat, G, q), (rows_61, G61, q1)):
            rt, rp, rm = relative_temperature(gg, qq)
            rows.append({'idx': i, 'key': f'synth/{stem(k)}/{j}/{kind}', 'frame': f'synth_{i}', 'group': 'EXT', 'obj': 0, 'label': lab, 'cat': '',
                         'eo_crack_count': 0, 'rel_mean': f'{rt:.2f}', 'rel_p95': f'{rp:.2f}', 'intra_max': f'{rm:.2f}', 'quad': ''})
        i += 1
    if fi % 300 == 0:
        print('frames', fi, 'samples', i, round(time.time() - t0), 's', file=sys.stderr, flush=True)
nat.flush(); s61.flush()
n_syn = i


def merge(src_dir, syn_arr, syn_rows, name):
    d = OUT / name; d.mkdir(exist_ok=True)
    src = np.load(str(src_dir / 'crops_IR.npy'), mmap_mode='r'); n0 = len(src)
    out = np.lib.format.open_memmap(str(d / 'crops_IR.npy'), mode='w+', dtype=np.uint8, shape=(n0 + n_syn,) + src.shape[1:])
    for a in range(0, n0, 4000):
        b = min(a + 4000, n0)
        out[a:b] = src[a:b]
    out[n0:] = syn_arr[:n_syn]; out.flush()
    rows = list(csv.DictReader(open(src_dir / 'manifest_IR.csv', encoding='utf-8')))
    assert [int(r['idx']) for r in rows] == list(range(n0)), 'source manifest idx not 0..n-1'
    fields = list(rows[0].keys())
    with open(d / 'manifest_IR.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
        for r in syn_rows[:n_syn]:
            rr = dict(r); rr['idx'] = n0 + int(r['idx']); w.writerow({c: rr.get(c, '') for c in fields})
    return str(d), n0


p_nat, n0a = merge(ROOT / 'data/derived/crops_rect', nat, rows_nat, 'merged_native')
p_61, n0b = merge(ROOT / 'data/derived/crops_rect_simhe_s61', s61, rows_61, 'merged_s61')
# 預覽：合成 s61 各型 6 張＋真資料 s61 的 G03 熱點 6、被標正常的亮斑（G10）6
real = np.load(str(ROOT / 'data/derived/crops_rect_simhe_s61' / 'crops_IR.npy'), mmap_mode='r')
man = list(csv.DictReader(open(ROOT / 'data/derived/crops_rect_simhe_s61' / 'manifest_IR.csv', encoding='utf-8')))
S1 = json.loads((ROOT / 'code_releases' / 'vlmhn-5bd76ec' / 'v3b_stage1_out.json').read_text(encoding='utf-8'))
spot = {(r[2], int(r[3])) for r in S1['train'] if r[1] == 'normal' and r[5] >= 0 and r[0] == 'G10'}
g03hot = [int(r['idx']) for r in man if r['group'] == 'G03' and r['label'] == 'hotspot' and int(r['obj']) % 2 == 0]
g10sp = [int(r['idx']) for r in man if int(r['obj']) % 2 == 0 and (r['key'], int(r['obj']) // 2) in spot]


def tile(a, txt):
    t = cv2.cvtColor(cv2.resize(a, (100, 160), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    cv2.rectangle(t, (0, 0), (100, 12), (0, 0, 0), -1)
    cv2.putText(t, txt, (2, 9), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, cv2.LINE_AA)
    return t


rows_out = []
for kind in TYPES:
    ids = [r['idx'] for r in rows_61 if r['key'].endswith(kind)][:6]
    rows_out.append((f'SYNTH {kind}', [tile(s61[x, 0], kind[:12]) for x in ids]))
rows_out.append(('REAL G03 official HOT (s61)', [tile(real[x, 0], 'G03 hot') for x in rng.sample(g03hot, 6)]))
rows_out.append(('REAL G10 labelled-normal bright spot (s61)', [tile(real[x, 0], 'G10 spot') for x in rng.sample(g10sp, 6)]))
blocks = []
for title, ts in rows_out:
    hdr = np.zeros((18, 6 * 104, 3), np.uint8); cv2.putText(hdr, title, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    line = []
    for t in ts:
        line += [t, np.full((160, 4, 3), 40, np.uint8)]
    blocks += [hdr, np.concatenate(line, 1)]
img = np.concatenate(blocks, 0)
ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 92])
print('SYNTH ' + json.dumps({'n_syn': n_syn, 'n_pos': sum(1 for r in rows_61 if r['label'] == 'hotspot'), 'merged_native': p_nat, 'merged_s61': p_61,
                             'n_real': [n0a, n0b], 'seconds': time.time() - t0, 'sheet': base64.b64encode(buf.tobytes()).decode()}))
