# 經 stdin 送到 5090（只讀，診斷用，不用於目視判斷）：指定旗標各出一格「往左右各多看半片、上下多看一點」的原色放大圖（2 倍），
# 這片與鄰片的偵測框只畫四個角的小記號（不蓋住邊緣）：白＝這片、青＝有旗標的鄰片、綠＝沒旗標的鄰片。
# 方位自查：8 種頂點順序各拉正一次，和部署切片（crops_IR.npy）的相關最高者為準，並回報相關。
import base64, csv, json, pathlib, sys
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'vlmhn-5bd76ec'
sys.path.insert(1, str(REL / 'src'))
import numpy as np, cv2
from spkit.data.ironbow import IronbowLUT
KEYS = json.loads(r"""__KEYS__"""); FLAG = set(json.loads(r"""__FLAG__"""))
det = json.loads((ROOT / 'runs/submit/v5c/det_ir.json').read_text(encoding='utf-8'))['pred']
kk_of = {pathlib.Path(k).stem: k for k in det}
lut = IronbowLUT.load(str(ROOT / 'data/derived/ironbow_lut.json'))
man0 = {}
for r in csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8')):
    man0[(pathlib.Path(r['key']).stem, int(r['obj']))] = int(r['idx'])
arr0 = np.load(ROOT / 'runs/submit/v5c/crops_ir/crops_IR.npy', mmap_mode='r')
H, W = 128, 80; OX, OY, Z = 40, 24, 2
DST = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)


def orderings(points):
    p = np.asarray(points, np.float32)
    if len(p) != 4:
        p = cv2.boxPoints(cv2.minAreaRect(p))
    c = p.mean(0); p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
    out = []
    for q in (p, p[::-1]):
        for s in range(4):
            out.append(np.roll(q, -s, axis=0).astype(np.float32))
    return out


def ticks(img, pts, color):
    pts = np.asarray(pts, np.float32); n = len(pts)
    for i in range(n):
        a = pts[i]
        for b in (pts[(i + 1) % n], pts[(i - 1) % n]):
            d = b - a; L = float(np.linalg.norm(d))
            if L < 1:
                continue
            e = a + d / L * min(7.0, L / 3)
            cv2.line(img, (int(round(a[0])), int(round(a[1]))), (int(round(e[0])), int(round(e[1]))), color, 1, cv2.LINE_AA)


tiles = []; info = {}
cache = {}
for key in KEYS:
    s, o = key.split('|'); o = int(o); kk = kk_of[s]
    if kk not in cache:
        cache.clear(); cache[kk] = cv2.imread(str(ROOT / 'data/test/9_30_test_set' / kk), cv2.IMREAD_COLOR)
    img = cache[kk]; dep = np.asarray(arr0[man0[(s, o)], 0]).astype(np.float32)
    best = None
    for q in orderings(det[kk][o]['points']):
        g = lut.to_gray(cv2.warpPerspective(img, cv2.getPerspectiveTransform(q, DST), (W, H), flags=cv2.INTER_LINEAR)).astype(np.float32)
        c = float(np.corrcoef(g.ravel(), dep.ravel())[0, 1])
        if best is None or c > best[0]:
            best = (c, q)
    c, q = best
    dst = (DST + [OX, OY]) * Z; M = cv2.getPerspectiveTransform(q, dst.astype(np.float32))
    cw, ch = (W + 2 * OX) * Z, (H + 2 * OY) * Z
    t = cv2.warpPerspective(img, M, (cw, ch), flags=cv2.INTER_CUBIC)
    nb = 0
    for j, ob in enumerate(det[kk]):
        pp = np.asarray(ob['points'], np.float32)
        if len(pp) < 3:
            continue
        tp = cv2.perspectiveTransform(pp[None, :, :], M)[0]
        if j == o:
            ticks(t, tp, (255, 255, 255)); continue
        cx, cy = tp.mean(0)
        if -40 < cx < cw + 40 and -40 < cy < ch + 40:
            ticks(t, tp, (255, 255, 0) if f'{s}|{j}' in FLAG else (0, 255, 0)); nb += 1
    cv2.rectangle(t, (0, 0), (cw, 12), (0, 0, 0), -1)
    cv2.putText(t, f'{key} corr{c:.2f}', (2, 9), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA)
    tiles.append(t); info[key] = round(c, 3)
rows = []
PER = 3
for i in range(0, len(tiles), PER):
    line = []
    for t in tiles[i:i + PER]:
        line += [t, np.full((t.shape[0], 4, 3), 255, np.uint8)]
    line = np.concatenate(line, 1); full = PER * (tiles[0].shape[1] + 4)
    rows.append(np.pad(line, ((0, 0), (0, full - line.shape[1]), (0, 0)))); rows.append(np.full((4, full, 3), 255, np.uint8))
ok, buf = cv2.imencode('.jpg', np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 93])
print(json.dumps({'corr': info, 'sheet': base64.b64encode(buf.tobytes()).decode()}))
