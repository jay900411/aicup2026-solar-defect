# 經 stdin 送到 5090（只讀）：真實帶框方塊的跨邊亮度剖面（檢驗「暗框＝銳化下衝、深到貼近黑」）。
# 取暗環分數最高的 N 個旗標（darkframe 的 loc＝方塊左上角 y,x、邊長 s、環厚 t，切片座標）；
# 用清單裡的 quad 把「原始彩色」拉正成 80×128（warp_module），算亮度 Y；四側各取垂直於邊的剖面（沿邊中段 60% 平均）：
#   位置 d＝−5…+8 px（d<0 在方塊內、d=0 是方塊邊界、d>0 往外）。回報各側的中位剖面、各方塊「最暗處」的亮度與它在部署切片（色表反查灰階）裡的值、
#   同一切片裡板縫（部署灰階 ≤8）的亮度中位，以及方塊中心亮度。
import csv, json, pathlib, sys
ROOT = pathlib.Path(sys.executable).parents[2]
sys.path.insert(0, str(ROOT / 'code_releases' / 'hardneg-fb291de' / 'src'))
import numpy as np, cv2
from spkit.data.crops import warp_module
RING = json.loads(r"""__EXTRA__""")
man = {}
for r in csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8')):
    man[f"{pathlib.Path(r['key']).stem}|{int(r['obj'])}"] = (r['key'], np.array([[float(v) for v in p.split(',')] for p in r['quad'].split(';')], np.float32), int(r['idx']))
arr0 = np.load(ROOT / 'runs/submit/v5c/crops_ir/crops_IR.npy', mmap_mode='r')
H, W = 128, 80; DS = list(range(-5, 9))
prof = {s: [] for s in 'LRTB'}; rows = []; cache = {}
for key, (y0, x0, s, t) in RING:
    k, q, idx = man[key]
    if k not in cache:
        cache.clear(); cache[k] = cv2.imread(str(ROOT / 'data/test/9_30_test_set' / k), cv2.IMREAD_COLOR)
    c = warp_module(cache[k], q, 80, 128).astype(np.float32)
    Y = 0.114 * c[..., 0] + 0.587 * c[..., 1] + 0.299 * c[..., 2]
    dep = np.asarray(arr0[idx, 0]).astype(np.float32)
    x1, y1 = x0 + s, y0 + s; a0, a1 = int(round(0.2 * s)), int(round(0.8 * s))
    rec = {'key': key, 'center': round(float(Y[y0 + s // 2 - 1:y0 + s // 2 + 2, x0 + s // 2 - 1:x0 + s // 2 + 2].mean()), 1), 'gap': (round(float(np.median(Y[dep <= 8])), 1) if (dep <= 8).sum() >= 10 else None),
           'crop_p50': round(float(np.median(Y[dep > 8])), 1), 'sides': {}}
    for side in 'LRTB':
        p = []; pd = []
        for d in DS:
            if side == 'L':
                xx_ = x0 - d - (1 if d > 0 else 0) if d != 0 else x0; xs, ys = slice(xx_, xx_ + 1), slice(y0 + a0, y0 + a1)
            elif side == 'R':
                xx_ = x1 - 1 + d; xs, ys = slice(xx_, xx_ + 1), slice(y0 + a0, y0 + a1)
            elif side == 'T':
                yy_ = y0 - d - (1 if d > 0 else 0) if d != 0 else y0; xs, ys = slice(x0 + a0, x0 + a1), slice(yy_, yy_ + 1)
            else:
                yy_ = y1 - 1 + d; xs, ys = slice(x0 + a0, x0 + a1), slice(yy_, yy_ + 1)
            if xs.start < 0 or ys.start < 0 or xs.stop > W or ys.stop > H:
                p.append(None); pd.append(None)
            else:
                p.append(float(Y[ys, xs].mean())); pd.append(float(dep[ys, xs].mean()))
        if all(v is not None for v in p):
            prof[side].append(p)
            out_part = p[DS.index(1):]; j = int(np.argmin(out_part)); far = max(out_part[j:]) if j < len(out_part) else out_part[j]
            rec['sides'][side] = {'min': round(out_part[j], 1), 'min_d': j + 1, 'dep_at_min': round(pd[DS.index(1) + j], 1), 'rebound': round(far - out_part[j], 1), 'inside': round(float(np.mean(p[:4])), 1)}
    rows.append(rec)
med = {s: [round(float(v), 1) for v in np.median(np.array(prof[s]), axis=0)] if prof[s] else None for s in 'LRTB'}
print(json.dumps({'ds': DS, 'n': len(rows), 'n_side': {s: len(prof[s]) for s in 'LRTB'}, 'median_profile': med, 'rows': rows}))
