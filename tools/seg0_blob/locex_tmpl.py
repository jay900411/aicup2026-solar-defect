# 經 stdin 送到 5090（只讀）：「局部亮度超出量 R」——不論亮斑大小（修正孤立亮斑量尺 B 對大亮斑低估的問題）。
# 量法：部署切片灰階，σ2 平滑後，在「扣掉左緣場站亮帶（欄 <16）、上下各 4 列、非黑」的範圍裡取最大值，減去同範圍原始灰階的中位數。
#   另算 R_all（不扣左緣帶）。整片均勻（不論亮暗）→ R 小；有任何大小的亮斑或亮帶 → R 大。
# 輸出：全部 v25 旗標逐個的 [R, R_all, 最大值位置 x, y]；段 0 沒旗標模組隨機 3,000 個的 R 分位數。
import csv, json, pathlib, random, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
FLAG = json.loads(r"""__FLAG__"""); SEG0 = set(json.loads(r"""__SEG0__"""))
H, W = 128, 80
rows = [r for r in csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8')) if pathlib.Path(r['key']).stem in SEG0]
man0 = {f"{pathlib.Path(r['key']).stem}|{int(r['obj'])}": int(r['idx']) for r in rows}
arr0 = np.load(ROOT / 'runs/submit/v5c/crops_ir/crops_IR.npy', mmap_mode='r')


def locex(g):
    g = np.asarray(g).astype(np.float32); valid = g > 8
    s = cv2.GaussianBlur(g, (0, 0), 2.0)
    out = []
    for x0 in (16, 0):
        m = np.zeros((H, W), bool); m[4:H - 4, x0:W] = True; m &= valid
        if m.sum() < 500:
            out.append((0.0, 0, 0)); continue
        sm = np.where(m, s, -1e9); kk = int(np.argmax(sm)); py, px = divmod(kk, W)
        out.append((float(s[py, px] - np.median(g[m])), px, py))
    return out


F = {}
for k in FLAG:
    a, b = locex(arr0[man0[k], 0]); F[k] = [round(a[0], 1), round(b[0], 1), a[1], a[2]]
fs = set(FLAG); unf = [k for k in man0 if k not in fs]
rng = random.Random(28); pick = rng.sample(unf, 3000)
U = np.array([locex(arr0[man0[k], 0])[0][0] for k in pick])
print(json.dumps({'flags': F, 'unflagged_q': {p: round(float(np.percentile(U, p)), 1) for p in (50, 75, 90, 95, 99)}}))
