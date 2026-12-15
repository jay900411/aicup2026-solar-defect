# 11/23 要查的問題：同一塊板子在訓練集被標得相同，到了測試集會不會被標得不同，原因是什麼。
# 只看訓練集（訓練影像＋訓練標註＋既有色盤檔），不讀任何測試影像或測試標註。
# 每個被標熱點的訓練視角：原始線性灰階 vs 段 0 式成像（每張影格直方圖等化＋色盤＋色度降解析度，ironbow.render_he_pseudocolor）。
# 量：熱模組在同一張影格所有模組裡「模組內熱區突出程度」（p95−p50）的名次，線性 vs 等化；另做兩張拼圖給人看（只含訓練影像）。
import collections, io, json, os, sys, zipfile, pathlib
ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])  # <ROOT>\envs\py311\python.exe
sys.path.insert(0, str(ROOT/'code'/'src'))
import numpy as np, cv2  # noqa: E402
from spkit.data.labelme import load_train_gt, frame_ids  # noqa: E402
from spkit.data import ironbow  # noqa: E402
TR = ROOT/'data'/'train'/'9_16_train_set'/'train'
OUT = ROOT/'runs'/'research_20261123'/'trainview'; OUT.mkdir(parents=True, exist_ok=True)
frames = frame_ids(str(TR), 'IR')
gt = load_train_gt(str(TR), frames=frames, modalities=('IR',))
pal = ironbow.IronbowLUT.load(str(ROOT/'data'/'derived'/'ironbow_lut.json'), fast=False).palette
lab = {(fr, j): o['label'] for fr in frames for j, o in enumerate(gt.get(f'train/IR/image/{fr}.jpg') or [])}
parent = {}


def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x


for p in json.load(open(ROOT/'runs'/'research_20261114'/'train_ir_reshoot.json', encoding='utf-8'))['pairs']:
    if p.get('r') is None or p['r'] < 0.8:
        continue
    for i1, i2 in zip(p['i1'], p['i2']):
        u, v = (p['k1'], int(i1)), (p['k2'], int(i2))
        if u in lab and v in lab:
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
hot = sorted(k for k, v in lab.items() if v == 'hotspot')
eid = {}
ent = {k: eid.setdefault(find(k), len(eid)) for k in hot}
print('訓練 IR 影格', len(frames), '｜熱點觀測', len(hot), '｜實體', len(eid), flush=True)


def stats(img, eq, pts):
    m = np.zeros(img.shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(pts, np.float32)).astype(np.int32)], 1)
    m = m.astype(bool)
    if m.sum() < 20:
        return None
    a, b = img[m].astype(np.float32), eq[m].astype(np.float32)
    return (float(np.percentile(a, 95) - np.percentile(a, 50)), float(np.percentile(b, 95) - np.percentile(b, 50)),
            float((b >= 250).mean()))


rows = {}
by_frame = collections.defaultdict(list)
for k in hot:
    by_frame[k[0]].append(k[1])
cache = {}
for fr, js in by_frame.items():
    img = cv2.imread(str(TR/'IR'/'image'/f'{fr}.jpg'), cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue
    eq = ironbow.equalize_frame(img)
    objs = gt.get(f'train/IR/image/{fr}.jpg') or []
    st = [stats(img, eq, o['points']) for o in objs]
    ok = [s for s in st if s is not None]
    for j in js:
        s = st[j]
        if s is None:
            continue
        others = [x for i, x in enumerate(st) if x is not None and i != j]
        rl = sum(x[0] < s[0] for x in others) / max(1, len(others))
        re_ = sum(x[1] < s[1] for x in others) / max(1, len(others))
        rows[f'{fr}|{j}'] = {'ent': ent[(fr, j)], 'n_mod': len(ok), 'rank_lin': round(rl, 3), 'rank_eq': round(re_, 3),
                             's_lin': round(s[0], 1), 's_eq': round(s[1], 1), 'top_eq': round(s[2], 3)}
    cache[fr] = img
vals = list(rows.values())
summ = {'hot_views': len(vals),
        '線性名次≥0.9（在影格裡最突出的一成）': round(np.mean([v['rank_lin'] >= 0.9 for v in vals]), 3),
        '等化名次≥0.9': round(np.mean([v['rank_eq'] >= 0.9 for v in vals]), 3),
        '線性名次<0.5（不比一半模組突出）': round(np.mean([v['rank_lin'] < 0.5 for v in vals]), 3),
        '等化名次<0.5': round(np.mean([v['rank_eq'] < 0.5 for v in vals]), 3),
        '等化後名次下降>0.3': round(np.mean([v['rank_lin'] - v['rank_eq'] > 0.3 for v in vals]), 3)}
per_ent = collections.defaultdict(list)
for v in vals:
    per_ent[v['ent']].append(v)
summ['各實體（視角數、線性≥0.9 比例、等化≥0.9 比例、等化<0.5 比例）'] = sorted(
    [(e, len(v), round(np.mean([x['rank_lin'] >= 0.9 for x in v]), 2), round(np.mean([x['rank_eq'] >= 0.9 for x in v]), 2),
      round(np.mean([x['rank_eq'] < 0.5 for x in v]), 2)) for e, v in per_ent.items()], key=lambda t: -t[1])
print(json.dumps(summ, ensure_ascii=False), flush=True)


def tile(fr, j, S=150):
    img = cache.get(fr)
    if img is None:
        img = cv2.imread(str(TR/'IR'/'image'/f'{fr}.jpg'), cv2.IMREAD_GRAYSCALE); cache[fr] = img
    col = ironbow.render_he_pseudocolor(img, pal, jpeg_quality=95, chroma_down=4)
    q = np.asarray((gt[f'train/IR/image/{fr}.jpg'])[j]['points'], np.float32)
    x0, y0 = q.min(0); x1, y1 = q.max(0); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; side = max(x1 - x0, y1 - y0, 8) * 2.5
    X0, Y0, s = int(round(cx - side / 2)), int(round(cy - side / 2)), int(round(side))
    out = []
    for im in (cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), col):
        H, W = im.shape[:2]; pad = np.zeros((s, s, 3), np.uint8)
        sx0, sy0, sx1, sy1 = max(X0, 0), max(Y0, 0), min(X0 + s, W), min(Y0 + s, H)
        if sx1 > sx0 and sy1 > sy0:
            pad[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0] = im[sy0:sy1, sx0:sx1]
        t = cv2.resize(pad, (S, S), interpolation=cv2.INTER_AREA if s > S else cv2.INTER_CUBIC)
        qq = ((q - [X0, Y0]) * (S / s)).round().astype(np.int32)
        cv2.polylines(t, [qq], True, (0, 255, 0), 1)
        out.append(t)
    r = rows[f'{fr}|{j}']
    pair = np.concatenate(out, 1)
    cv2.putText(pair, f"L{r['rank_lin']:.2f} E{r['rank_eq']:.2f}", (4, S - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return pair


def sheet(keys_rows, path):
    lines = []
    for ks in keys_rows:
        ts = [tile(*k) for k in ks] + [np.zeros((150, 300, 3), np.uint8)] * (4 - len(ks))
        lines.append(np.concatenate(ts[:4], 1))
    big = np.concatenate(lines, 0)
    ok, buf = cv2.imencode('.jpg', big, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes()


ents = sorted(per_ent, key=lambda e: -len(per_ent[e]))[:8]
rows1 = []
for e in ents:
    ks = sorted([tuple([k.split('|')[0], int(k.split('|')[1])]) for k, v in rows.items() if v['ent'] == e], key=lambda k: rows[f'{k[0]}|{k[1]}']['rank_eq'])
    pick = [ks[0], ks[len(ks) // 3], ks[2 * len(ks) // 3], ks[-1]] if len(ks) >= 4 else ks
    rows1.append(pick)
worst = sorted(rows, key=lambda k: rows[k]['rank_eq'])[:16]
rows2 = [[tuple([k.split('|')[0], int(k.split('|')[1])]) for k in worst[i:i + 4]] for i in range(0, 16, 4)]
z = io.BytesIO()
with zipfile.ZipFile(z, 'w') as zf:
    zf.writestr('sheet_entities.jpg', sheet(rows1, None))
    zf.writestr('sheet_lowest_eq.jpg', sheet(rows2, None))
    zf.writestr('metrics.json', json.dumps({'summary': summ, 'rows': rows, 'sheet_entities': [[list(k) for k in r] for r in rows1]}, ensure_ascii=False))
(OUT/'trainview.zip').write_bytes(z.getvalue())
print('寫出', OUT/'trainview.zip', len(z.getvalue()), 'bytes', flush=True)
