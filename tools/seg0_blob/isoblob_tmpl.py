# 經 stdin 送到 5090（只讀）：「孤立亮斑」量尺（11/28）。和框內亮點量法（inside_spot）的差別：不排除貼邊與短邊中點，
# 而且要求亮斑「四周都比它暗」——沿左緣的大片白斑、整片亮的漸層不算（沿帶方向沒有對比）。
# 量法：切片灰階 → σ1.5 平滑 s；DoG（σ2−σ6，邊界鏡射）取最多 6 個極大值（互斥半徑 8 px）；每個候選：
#   core＝半徑 3.5 內 s 的平均；四個象限（右／下／左／上各 90°）在半徑 7～11 的環上取有效像素（在切片內、非黑）平均，
#   有效像素 <12 的象限不算；c_min＝core − 最亮的那個象限（至少要有 2 個象限）。孤立亮斑分數 B＝各候選 c_min 的最大值。
# 輸出：全部 v25 旗標逐個的 [B, x, y, core, 可用象限數]；沒旗標的段 0 模組隨機 3,000 個的 B 分位數與位置分布；診斷疊圖（低／門檻附近／高各 18 個）。
import base64, csv, json, pathlib, random, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
FLAG = json.loads(r"""__FLAG__"""); SEG0 = set(json.loads(r"""__SEG0__"""))
H, W = 128, 80
rows = list(csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8')))
man0 = {(pathlib.Path(r['key']).stem, int(r['obj'])): int(r['idx']) for r in rows}
arr0 = np.load(ROOT / 'runs/submit/v5c/crops_ir/crops_IR.npy', mmap_mode='r')
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)


def isoblob(g):
    g = np.asarray(g).astype(np.float32); valid = g > 8
    s = cv2.GaussianBlur(g, (0, 0), 1.5)
    d = cv2.GaussianBlur(g, (0, 0), 2.0) - cv2.GaussianBlur(g, (0, 0), 6.0)
    d = np.where(valid, d, -1e9)
    best = (-1e9, 0, 0, 0.0, 0)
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
                best = (c, px, py, core, len(qs))
        d[r2 <= 64] = -1e9
    return best


F = {}
for k in FLAG:
    s_, o = k.split('|'); F[k] = isoblob(arr0[man0[(s_, int(o))], 0])
fset = set(FLAG)
unf = [r for r in rows if pathlib.Path(r['key']).stem in SEG0 and f"{pathlib.Path(r['key']).stem}|{int(r['obj'])}" not in fset]
rng = random.Random(28); pick = rng.sample(unf, 3000)
U = [isoblob(arr0[int(r['idx']), 0]) for r in pick]
ub = np.array([u[0] for u in U])
q = {p: round(float(np.percentile(ub, p)), 2) for p in (50, 75, 90, 95, 98, 99)}
thr = q[95]


def zone(x, y):
    if x >= 66.7:
        return 'right'
    if x < 13.3:
        return 'left'
    if y < 12.8 or y >= 115.2:
        return 'short_mid' if abs(x - 40) < 10 else 'short_other'
    return 'inner'


def tile(k, z=2):
    s_, o = k.split('|'); g = np.asarray(arr0[man0[(s_, int(o))], 0])
    t = cv2.cvtColor(cv2.resize(g, (W * z, H * z), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
    b, px, py, core, nq = F[k]
    cv2.circle(t, (int(px * z), int(py * z)), 9 * z // 2 + 6, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.rectangle(t, (0, 0), (t.shape[1], 12), (0, 0, 0), -1)
    cv2.putText(t, f'{k} B{b:.0f}', (2, 9), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, cv2.LINE_AA)
    return t


order = sorted(FLAG, key=lambda k: F[k][0])
near = sorted(FLAG, key=lambda k: abs(F[k][0] - thr))[:18]; near.sort(key=lambda k: F[k][0])
blocks = []
for name, ks in (('LOW', order[:18]), ('NEAR THR', near), ('HIGH', order[-18:])):
    hd = np.zeros((16, 9 * 164, 3), np.uint8); cv2.putText(hd, name, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA); blocks.append(hd)
    for j in range(0, 18, 9):
        line = []
        for k in ks[j:j + 9]:
            t = tile(k); line += [t, np.full((t.shape[0], 4, 3), 255, np.uint8)]
        blocks.append(np.concatenate(line, 1))
ok, buf = cv2.imencode('.jpg', np.concatenate(blocks, 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
import collections
print(json.dumps({'flags': {k: [round(F[k][0], 2), int(F[k][1]), int(F[k][2]), round(F[k][3], 1), int(F[k][4])] for k in FLAG},
                  'unflagged_q': q, 'unflagged_zone_above_p95': dict(collections.Counter(zone(u[1], u[2]) for u in U if u[0] >= thr)),
                  'unflagged_n': len(U), 'sheet': base64.b64encode(buf.tobytes()).decode()}))
