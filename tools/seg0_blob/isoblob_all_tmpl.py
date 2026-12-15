# 經 stdin 送到 5090（只讀）：孤立亮斑量尺（同 isoblob_tmpl.py 的 isoblob）套到段 0 全部模組，回傳逐模組 [B, x, y, core]。
import csv, json, pathlib, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
SEG0 = set(json.loads(r"""__SEG0__"""))
FLAG = json.loads(r"""__FLAG__""")
H, W = 128, 80
rows = [r for r in csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8')) if pathlib.Path(r['key']).stem in SEG0]
arr0 = np.load(ROOT / 'runs/submit/v5c/crops_ir/crops_IR.npy', mmap_mode='r')
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)


def isoblob(g):
    g = np.asarray(g).astype(np.float32); valid = g > 8
    s = cv2.GaussianBlur(g, (0, 0), 1.5)
    d = cv2.GaussianBlur(g, (0, 0), 2.0) - cv2.GaussianBlur(g, (0, 0), 6.0)
    d = np.where(valid, d, -1e9)
    best = (-1e9, 0, 0, 0.0)
    for _ in range(6):
        kk = int(np.argmax(d)); py, px = divmod(kk, W)
        if d[py, px] <= -1e8:
            break
        r2 = (xx - px) ** 2 + (yy - py) ** 2
        core = float(s[r2 <= 3.5 ** 2].mean())
        ring = (r2 >= 49) & (r2 <= 121) & valid
        ang = np.arctan2(yy - py, xx - px)
        qs = []
        for lo, hi in ((-np.pi / 4, np.pi / 4), (np.pi / 4, 3 * np.pi / 4), (-3 * np.pi / 4, -np.pi / 4)):
            m = ring & (ang >= lo) & (ang < hi)
            if int(m.sum()) >= 12:
                qs.append(float(s[m].mean()))
        m = ring & ((ang >= 3 * np.pi / 4) | (ang < -3 * np.pi / 4))
        if int(m.sum()) >= 12:
            qs.append(float(s[m].mean()))
        if len(qs) >= 2:
            c = core - max(qs)
            if c > best[0]:
                best = (c, px, py, core)
        d[r2 <= 64] = -1e9
    return best


out = {}
for r in rows:
    b = isoblob(arr0[int(r['idx']), 0])
    g = np.asarray(arr0[int(r['idx']), 0])
    out[f"{pathlib.Path(r['key']).stem}|{int(r['obj'])}"] = [round(b[0], 1), int(b[1]), int(b[2]), round(b[3]), int(np.median(g[g > 8])) if (g > 8).any() else 0]
print(json.dumps({'n': len(out), 'mods': out}))
