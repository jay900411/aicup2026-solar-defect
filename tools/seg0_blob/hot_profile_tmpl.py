# 經 stdin 送到 5090（只讀，11/29 晚：根據上傳結果反推真實熱點和合成資料在亮度分布、亮點、暗部上差在哪）：
# 每張切片（模組通道，灰階）量同一組數字：
#   亮度分布：中位 p50、p90−p10、近飽和比例（≥250）、細紋理（高通標準差）。
#   亮點：最亮處離中位多遠（peak）、亮點面積（峰值與中位一半以上、和峰值連通的像素數）、緊實度（面積÷外接框）、細長度、
#        亮點中心的橫向位置（0＝左緣、1＝右緣）與縱向位置、亮點離切片邊緣最近幾像素。
#   暗部：亮點外圍一圈（外擴 2～6 px 的環）比中位暗多少、整片偏暗像素比例（< 中位−20）。
# 對象：段 0 全部 1052 個旗標（部署切片）；新版（v2）與舊版（2gsxb，加模糊）的合成各型，每型隨機 600 片；
#        訓練集真實熱點列（段 0 尺度那份，新版 s61v2 與舊版 s61b），給「真熱點在訓練裡長什麼樣」對照。
import csv, json, pathlib, random, re, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
FLAGS = json.loads(r"""__FLAGS__""")


def prof(c):
    g0 = np.asarray(c).astype(np.float32)
    m = g0 > 8
    if m.sum() < 300:
        return None
    g = cv2.GaussianBlur(g0, (0, 0), 1.0)
    inner = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if inner.sum() < 100:
        return None
    v = g0[m]; p50 = float(np.median(v)); p10, p90 = np.percentile(v, [10, 90])
    gi = np.where(inner, g, -1e9); k = int(np.argmax(gi)); py, px = divmod(k, g.shape[1]); peak = float(g[py, px]) - p50
    H, W = g.shape
    if peak < 3:
        area, comp, elong, edge, ring = 0.0, 0.0, 1.0, float(min(px, py, W - 1 - px, H - 1 - py)), 0.0
    else:
        thr = p50 + 0.5 * peak
        mk = ((g >= thr) & inner).astype(np.uint8)
        n, lab = cv2.connectedComponents(mk, connectivity=8)
        sp = lab == lab[py, px]
        ys, xs = np.nonzero(sp); area = float(len(ys))
        bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1; comp = area / float(bw * bh)
        if len(ys) >= 5:
            ev = np.linalg.eigvalsh(np.cov(np.vstack([xs, ys])) + 1e-6 * np.eye(2)); elong = float(np.sqrt(max(ev[1], 1e-6) / max(ev[0], 1e-6)))
        else:
            elong = 1.0
        edge = float(min(xs.min(), ys.min(), W - 1 - xs.max(), H - 1 - ys.max()))
        d6 = cv2.dilate(sp.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool); d2 = cv2.dilate(sp.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        ann = d6 & ~d2 & m
        ring = float(np.median(g0[ann]) - p50) if ann.sum() >= 10 else 0.0
    hp = g0 - cv2.GaussianBlur(g0, (0, 0), 2.0)
    return {'p50': p50, 'spread': float(p90 - p10), 'sat': float((v >= 250).mean()), 'tex': float(hp[inner].std()), 'peak': peak, 'area': area,
            'comp': comp, 'elong': elong, 'x': px / (W - 1), 'y': py / (H - 1), 'edge': edge, 'ring': ring, 'dark': float((v < p50 - 20).mean())}


out = {'flags': {}, 'synth': {}, 'train_hot': {}}
man0 = {}
for r in csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8')):
    man0[(pathlib.Path(r['key']).stem, int(r['obj']))] = int(r['idx'])
arr0 = np.load(ROOT / 'runs/submit/v5c/crops_ir/crops_IR.npy', mmap_mode='r')
for k in FLAGS:
    s, o = k.split('|'); p = prof(arr0[man0[(s, int(o))], 0])
    if p is not None:
        out['flags'][k] = {a: round(b, 4) for a, b in p.items()}
rng = random.Random(1129)
for tag, d in (('v2', A / 'merged2v2_s61'), ('old', A / 'merged2gsxb_s61')):
    rows = list(csv.DictReader(open(d / 'manifest_IR.csv', encoding='utf-8')))
    arr = np.load(d / 'crops_IR.npy', mmap_mode='r')
    byk = {}
    for r in rows:
        if r['group'] == 'EXT':
            byk.setdefault(re.sub(r'\d+', '#', r['key'].split('/')[-1]), []).append(int(r['idx']))
        elif r['label'] == 'hotspot' and int(r['obj']) % 2 == 0:
            byk.setdefault('real_train_hot', []).append(int(r['idx']))
    for kind, ids in byk.items():
        ps = [prof(arr[i, 0]) for i in rng.sample(ids, min(600, len(ids)))]
        ps = [p for p in ps if p is not None]
        out['synth' if kind != 'real_train_hot' else 'train_hot'][f'{tag}|{kind}'] = {a: [round(float(np.percentile([p[a] for p in ps], q)), 4) for q in (25, 50, 75)] for a in ps[0]} | {'n': len(ps)}
print(json.dumps(out, ensure_ascii=False))
