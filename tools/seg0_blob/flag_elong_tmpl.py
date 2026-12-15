# 經 stdin 送到 5090（只讀）：段 0 全部 v25 旗標（1,052）逐個量 (1) 熱區細長度（和 78 號圖同一個函式）與半高熱區的外接框、面積
# (2) 沿邊白斑型（和 whiteblotch_dist_remote.py 同一個 white_stats）。回傳逐旗標數值，本機再和各名單交叉。
import json, pathlib, csv, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
FLAG = json.loads(r"""__FLAG__""")
H, W = 128, 80; MB = 4
man0 = {}
for r in csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8')):
    man0[(pathlib.Path(r['key']).stem, int(r['obj']))] = int(r['idx'])
arr0 = np.load(ROOT / 'runs/submit/v5c/crops_ir/crops_IR.npy', mmap_mode='r')


def elong(g):
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.0)
    m = np.zeros_like(g, bool); m[MB:H - MB, MB:W - MB] = True
    med = float(np.median(g[m])); gm = np.where(m, g, -1e9); kk = int(np.argmax(gm)); py, px = divmod(kk, W); pk = float(g[py, px])
    if pk - med < 8:
        return 0.0, [0, 0, 0, 0], 0
    mask = ((g >= (med + pk) / 2) & m).astype(np.uint8)
    n, lab = cv2.connectedComponents(mask, connectivity=4); ys, xs = np.nonzero(lab == lab[py, px])
    bb = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    if len(ys) < 6:
        return 0.0, bb, int(len(ys))
    ev = np.linalg.eigvalsh(np.cov(np.vstack([xs, ys])))
    return float(np.sqrt(max(ev[1], 1e-6) / max(ev[0], 1e-6))), bb, int(len(ys))


def white_stats(g):
    g = np.asarray(g).astype(np.uint8); third = W // 3
    L, R = g[6:H - 6, 3:3 + third], g[6:H - 6, W - 3 - third:W - 3]
    side = L if (L >= 240).sum() >= (R >= 240).sum() else R
    n, lab, st_, _ = cv2.connectedComponentsWithStats((side >= 240).astype(np.uint8))
    areas = [int(st_[j, cv2.CC_STAT_AREA]) for j in range(1, n) if st_[j, cv2.CC_STAT_AREA] >= 3]
    return len(areas), float(sum(areas)) / side.size


out = {}
for k in FLAG:
    s, o = k.split('|'); g = np.asarray(arr0[man0[(s, int(o))], 0])
    e, bb, area = elong(g); nb, fr = white_stats(g)
    out[k] = [round(e, 3), bb, area, nb, round(fr, 4)]
print(json.dumps(out))
