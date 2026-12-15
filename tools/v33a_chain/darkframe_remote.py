# 經 stdin 送到 5090（只讀，不用標註）：段 0 現行熱點旗標的「方形暗環」量測，加上 sim05 段 0 分數（歸因表用）。
# 切片：測試影像 → 亮度反查（to_gray_luma）→ warp_module 80×128（同 v5c 的框）。
# 暗環：方塊邊長 s∈{7,9,11,13,15,17}、環厚 t∈{2,3}；外框（s+2t）距切片邊 ≥2 px；分數＝min(環內−環, 環外一圈−環)（灰階差），取所有位置與大小的最大值。
# 出 22 號確認圖：最高 40、中段 20、20 號圖上的 7 個量法自查樣本（只用來確認量到的是方塊本身，不拿來調參數），疊上量到的方塊。stdout JSON。
import base64, csv, json, pathlib, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
sys.path.insert(0, str(ROOT / 'code_releases' / 'hardneg-fb291de' / 'src'))
from spkit.data.crops import warp_module
from spkit.data.ironbow import IronbowLUT
FLAGS = json.loads(r"""__FLAGS__""")   # 'stem|v5c'，1,052 個
SEEN = json.loads(r"""__SEEN__""")     # 20 號圖上的 7 個量法自查樣本
lut = IronbowLUT.load(str(ROOT / 'data/derived/ironbow_lut.json'), fast=True)
man = {}
for r in csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8')):
    man[(pathlib.Path(r['key']).stem, int(r['obj']))] = (r['key'], np.array([[float(v) for v in p.split(',')] for p in r['quad'].split(';')], np.float32))


def ring_score(g):
    g = g.astype(np.float64); H, W = g.shape
    ii = np.zeros((H + 1, W + 1)); ii[1:, 1:] = g.cumsum(0).cumsum(1)
    best = (-1e9, None)
    for s in (7, 9, 11, 13, 15, 17):
        for t in (2, 3):
            if s - 2 * t < 3:
                continue
            o = s + 2 * t; m = 2
            ys = np.arange(m, H - o - m + 1); xs = np.arange(m, W - o - m + 1)
            if len(ys) == 0 or len(xs) == 0:
                continue
            Y, X = np.meshgrid(ys, xs, indexing='ij')
            box = lambda y0, x0, n: ii[y0 + n, x0 + n] - ii[y0, x0 + n] - ii[y0 + n, x0] + ii[y0, x0]  # noqa: E731
            so, ss, si = box(Y, X, o), box(Y + t, X + t, s), box(Y + 2 * t, X + 2 * t, s - 2 * t)
            mi = si / (s - 2 * t) ** 2; mr = (ss - si) / (s * s - (s - 2 * t) ** 2); ms = (so - ss) / (o * o - s * s)
            sc = np.minimum(mi - mr, ms - mr)
            k = np.unravel_index(int(np.argmax(sc)), sc.shape)
            if sc[k] > best[0]:
                best = (float(sc[k]), (int(Y[k]) + t, int(X[k]) + t, s, t))
    return best


cache = {}
out = {}
for key2 in FLAGS:
    st, i = key2.split('|'); key, q = man[(st, int(i))]
    if key not in cache:
        cache.clear(); img = cv2.imread(str(ROOT / 'data/test/9_30_test_set' / key), cv2.IMREAD_COLOR); cache[key] = lut.to_gray_luma(img)
    g = warp_module(cache[key], q, 80, 128)
    sc, loc = ring_score(g)
    out[key2] = {'score': round(sc, 2), 'loc': loc, 'p90': float(np.percentile(g, 90))}
# sim05 段 0 分數
sim = {}
for s in range(3):
    d = json.loads((ROOT / f'runs/research_20261119/lp/seg0_sim05_s{s}.json').read_text(encoding='utf-8'))
    m = {(pathlib.Path(k).stem, int(e['obj'])): float(e['lp_cls'][1]) for k, lst in d.items() for e in lst}
    sim[f'sim05_s{s}'] = [m[(k.split('|')[0], int(k.split('|')[1]))] for k in FLAGS]
# 22 號確認圖
order = sorted(FLAGS, key=lambda k: -out[k]['score'])
mid = order[len(order) // 2 - 10:len(order) // 2 + 10]


def tile(k, tag):
    st, i = k.split('|'); key, q = man[(st, int(i))]
    img = cv2.imread(str(ROOT / 'data/test/9_30_test_set' / key), cv2.IMREAD_COLOR)
    g = warp_module(lut.to_gray_luma(img), q, 80, 128); c = np.stack([warp_module(img[..., j], q, 80, 128) for j in range(3)], -1)
    G = cv2.resize(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), (160, 256), interpolation=cv2.INTER_NEAREST)
    C = cv2.resize(c, (160, 256), interpolation=cv2.INTER_NEAREST)
    y, x, s, t = out[k]['loc']
    for T_ in (G, C):
        cv2.rectangle(T_, (2 * x, 2 * y), (2 * (x + s) - 1, 2 * (y + s) - 1), (0, 255, 0), 1)
    t_ = np.concatenate([C, np.full((256, 2, 3), 40, np.uint8), G], 1)
    cv2.rectangle(t_, (0, 0), (t_.shape[1], 12), (0, 0, 0), -1)
    cv2.putText(t_, f'{tag} {st}#{i} sc={out[k]["score"]:.0f}', (2, 9), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, cv2.LINE_AA)
    return t_


groups = [('TOP 40 dark-ring score (pseudo | luma gray, detected square in green)', [tile(k, f'T{j + 1}') for j, k in enumerate(order[:40])]),
          ('MIDDLE 20 (median score)', [tile(k, f'M{j + 1}') for j, k in enumerate(mid)]),
          ('the 7 dark-frame flags reviewed on sheet 20 (self-check only)', [tile(k, t) for k, t in SEEN])]
per = 8; blocks = []
for title, ts in groups:
    Wd = per * (ts[0].shape[1] + 4)
    hdr = np.zeros((20, Wd, 3), np.uint8); cv2.putText(hdr, title, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    blocks.append(hdr)
    for j in range(0, len(ts), per):
        row = ts[j:j + per]
        while len(row) < per:
            row.append(np.zeros_like(ts[0]))
        line = []
        for t_ in row:
            line += [t_, np.full((t_.shape[0], 4, 3), 255, np.uint8)]
        blocks.append(np.concatenate(line, 1))
img = np.concatenate(blocks, 0)
ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 88])
print(json.dumps({'ring': out, 'sim05': sim, 'sheet': base64.b64encode(buf.tobytes()).decode()}))
