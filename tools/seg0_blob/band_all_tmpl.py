# 經 stdin 送到 5090（只讀、CPU）：「右緣直立亮帶」量尺（和 78 號／v34d 同一個 elong 函式：σ1 平滑、取最高點、半高連通區、主軸長寬比）套到
#   A. 段 0 全部模組（部署切片）——逐模組回傳 [細長度, 外接框 x0,y0,x1,y1, 面積, 峰值−中位數]；
#   B. 訓練集段 0 尺度模擬切片（crops_rect_simhe_s61，每模組一列）——各航次官方熱點與一般正常的同一組數，加影格名（算實體／影格數用）。
import csv, json, pathlib, random, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
SEG0 = set(json.loads(r"""__SEG0__"""))
H, W = 128, 80; MB = 4


def feat(g):
    g = cv2.GaussianBlur(np.asarray(g).astype(np.float32), (0, 0), 1.0)
    m = np.zeros_like(g, bool); m[MB:H - MB, MB:W - MB] = True
    med = float(np.median(g[m])); gm = np.where(m, g, -1e9); kk = int(np.argmax(gm)); py, px = divmod(kk, W); pk = float(g[py, px])
    if pk - med < 8:
        return [0.0, 0, 0, 0, 0, 0, round(pk - med, 1)]
    mask = ((g >= (med + pk) / 2) & m).astype(np.uint8)
    n, lab = cv2.connectedComponents(mask, connectivity=4); ys, xs = np.nonzero(lab == lab[py, px])
    bb = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    if len(ys) < 6:
        return [0.0] + bb + [int(len(ys)), round(pk - med, 1)]
    ev = np.linalg.eigvalsh(np.cov(np.vstack([xs, ys])))
    return [round(float(np.sqrt(max(ev[1], 1e-6) / max(ev[0], 1e-6))), 3)] + bb + [int(len(ys)), round(pk - med, 1)]


rows0 = [r for r in csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8')) if pathlib.Path(r['key']).stem in SEG0]
arr0 = np.load(ROOT / 'runs/submit/v5c/crops_ir/crops_IR.npy', mmap_mode='r')
A = {f"{pathlib.Path(r['key']).stem}|{int(r['obj'])}": feat(arr0[int(r['idx']), 0]) for r in rows0}
DT = ROOT / 'data/derived/crops_rect_simhe_s61'
rowsT = [r for r in csv.DictReader(open(DT / 'manifest_IR.csv', encoding='utf-8')) if int(r['obj']) % 2 == 0 and r['label'] in ('hotspot', 'solar_panel')]
arrT = np.load(DT / 'crops_IR.npy', mmap_mode='r')
rng = random.Random(29); Tout = []
byg = {}
for r in rowsT:
    byg.setdefault((r['group'], r['label']), []).append(r)
for (g, lab), rs in sorted(byg.items()):
    if lab == 'solar_panel' and len(rs) > 1500:
        rs = [rs[i] for i in sorted(rng.sample(range(len(rs)), 1500))]
    for r in rs:
        Tout.append([g, lab, r['frame'], int(r['obj']) // 2] + feat(arrT[int(r['idx']), 0]))
print(json.dumps({'seg0': A, 'train': Tout}))
