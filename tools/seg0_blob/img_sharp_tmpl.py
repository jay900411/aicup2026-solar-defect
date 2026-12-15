# 經 stdin 送到 5090（只讀）：段 0 每張影格的清晰度（看結果前寫定的三個量，都在色表反查的灰階上算）：
#   S1＝梯度強度第 99 百分位 ÷（灰階第 95−第 5 百分位）——最強邊緣有多陡；
#   S2＝模組內部高頻／中頻能量比的中位數（部署切片內部，高頻＝σ1.2−σ2.5、中頻＝σ2.5−σ6；只取沒旗標的模組）；
#   S3＝板縫暗線的寬度代理：整張影格 ≤8（黑）像素比例。
import csv, json, pathlib, sys
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'vlmhn-5bd76ec'
sys.path.insert(1, str(REL / 'src'))
import numpy as np, cv2
from spkit.data.ironbow import IronbowLUT
SEG0 = set(json.loads(r"""__SEG0__""")); FLAG = set(json.loads(r"""__FLAG__"""))
det = json.loads((ROOT / 'runs/submit/v5c/det_ir.json').read_text(encoding='utf-8'))['pred']
kk_of = {pathlib.Path(k).stem: k for k in det}
lut = IronbowLUT.load(str(ROOT / 'data/derived/ironbow_lut.json'))
rows = [r for r in csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8')) if pathlib.Path(r['key']).stem in SEG0]
arr0 = np.load(ROOT / 'runs/submit/v5c/crops_ir/crops_IR.npy', mmap_mode='r')
by = {}
for r in rows:
    by.setdefault(pathlib.Path(r['key']).stem, []).append((int(r['obj']), int(r['idx'])))
out = {}
for s in sorted(SEG0):
    img = cv2.imread(str(ROOT / 'data/test/9_30_test_set' / kk_of[s]), cv2.IMREAD_COLOR)
    g = lut.to_gray(img).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy); nb = g > 8
    rng = float(np.percentile(g[nb], 95) - np.percentile(g[nb], 5)) if nb.any() else 1.0
    s1 = float(np.percentile(mag[nb], 99)) / max(rng, 1.0)
    rat = []
    for o, idx in by.get(s, []):
        if f'{s}|{o}' in FLAG:
            continue
        c = np.asarray(arr0[idx, 0]).astype(np.float32)
        hi = cv2.GaussianBlur(c, (0, 0), 1.2) - cv2.GaussianBlur(c, (0, 0), 2.5)
        mid = cv2.GaussianBlur(c, (0, 0), 2.5) - cv2.GaussianBlur(c, (0, 0), 6.0)
        a, b = float(hi[14:114, 12:68].var()), float(mid[14:114, 12:68].var())
        if b > 1e-3:
            rat.append(a / b)
    out[s] = [round(s1, 4), round(float(np.median(rat)), 4) if rat else None, round(float((g <= 8).mean()), 4), len(rat), round(rng, 1)]
print(json.dumps(out))
