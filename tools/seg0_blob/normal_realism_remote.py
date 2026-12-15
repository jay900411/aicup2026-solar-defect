# 經 stdin 送到 5090（只讀，11/29：檢查模擬有沒有對照測試集的實際情況、正常板子模擬得像不像）：
# 真實＝段 0 測試影像的沒旗標模組（runs/submit/v5c/crops_ir，部署切片，模型實際看到的灰階；絕大多數是正常）；
# 模擬＝訓練用的段 0 尺度正常模組（simhe_s61b：訓練航次的正常板，走段 0 成像模擬＋σ1.3 模糊；訓練時一半機率用這份）。
# 各隨機 3000 片（固定種子），算簡單量：亮度中位、片內起伏（p95−p50）、亮白比例（≥240）、近飽和比例（≥250）、細紋理（高通標準差）、
# 邊緣暗圈（外圈 4 px 中位 − 內部中位）、左右半邊亮度差、最亮 2% 像素離中位多遠。
# 比分位數，用這些量做「真或模擬」的邏輯迴歸（5 折 AUC）——分得越開越不像，係數指出哪裡不像。另出一張目視用的兩區圖。
import base64, csv, json, pathlib, random, sys
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
SK = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
FLAGS = set(json.loads(r"""__FLAGS__"""))
SEG0 = set(json.loads(r"""__SEG0__"""))
rng = random.Random(1129)
man0 = [(pathlib.Path(r['key']).stem, int(r['obj']), int(r['idx'])) for r in csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8'))]
real_ids = [i for s, o, i in man0 if s in SEG0 and f'{s}|{o}' not in FLAGS]
arr0 = np.load(ROOT / 'runs/submit/v5c/crops_ir/crops_IR.npy', mmap_mode='r')
sb = SK / 'simhe_s61b'
sim_ids = [int(r['idx']) for r in csv.DictReader(open(sb / 'manifest_IR.csv', encoding='utf-8')) if r['label'] == 'solar_panel' and int(r['obj']) % 2 == 0]
sarr = np.load(sb / 'crops_IR.npy', mmap_mode='r')
N = 3000
ri = sorted(rng.sample(real_ids, N)); si = sorted(rng.sample(sim_ids, N))


def feats(g):
    g = g.astype(np.float32); m = g > 8
    if m.sum() < 200:
        return None
    v = g[m]; p50 = np.percentile(v, 50); p95 = np.percentile(v, 95); p98 = np.percentile(v, 98)
    hp = g - cv2.GaussianBlur(g, (0, 0), 2.0)
    er = cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    ring = m & ~er
    Hh, Ww = g.shape
    left = g[:, :Ww // 2][m[:, :Ww // 2]]; right = g[:, Ww // 2:][m[:, Ww // 2:]]
    return [p50, p95 - p50, float((v >= 240).mean()), float((v >= 250).mean()), float(hp[er].std()) if er.any() else 0.0,
            float(np.median(g[ring]) - np.median(g[er])) if er.any() and ring.any() else 0.0,
            float(abs(np.median(left) - np.median(right))) if len(left) and len(right) else 0.0, p98 - p50]


NAMES = ['亮度中位', '片內起伏', '亮白比例≥240', '近飽和比例≥250', '細紋理', '邊緣暗圈', '左右亮度差', '最亮2%離中位']
FR = [f for f in (feats(np.asarray(arr0[i, 0])) for i in ri) if f is not None]
FS = [f for f in (feats(np.asarray(sarr[i, 0])) for i in si) if f is not None]
FR, FS = np.array(FR), np.array(FS)
q = lambda a: [round(float(x), 3) for x in np.percentile(a, [10, 25, 50, 75, 90])]  # noqa: E731
out = {'n_real': len(FR), 'n_sim': len(FS), 'quantiles_10_25_50_75_90': {n: {'真實段0沒旗標': q(FR[:, j]), '模擬正常': q(FS[:, j])} for j, n in enumerate(NAMES)}}
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import StandardScaler
    X = np.vstack([FR, FS]); y = np.r_[np.ones(len(FR)), np.zeros(len(FS))]
    Xs = StandardScaler().fit_transform(X)
    out['logreg_auc_5fold'] = round(float(cross_val_score(LogisticRegression(max_iter=2000), Xs, y, cv=5, scoring='roc_auc').mean()), 3)
    lr = LogisticRegression(max_iter=2000).fit(Xs, y)
    out['logreg_coef_real_positive'] = {n: round(float(c), 3) for n, c in zip(NAMES, lr.coef_[0])}
    single = {}
    for j, n in enumerate(NAMES):
        single[n] = round(float(cross_val_score(LogisticRegression(max_iter=1000), Xs[:, [j]], y, cv=5, scoring='roc_auc').mean()), 3)
    out['single_feature_auc'] = single
except Exception as e:
    out['logreg_error'] = str(e)[:200]
# 兩區對照圖：真實段 0 沒旗標 12 片、模擬正常 12 片（各自隨機，不挑）
FONT = None
try:
    from PIL import Image, ImageDraw, ImageFont
    for fp in (r'C:\Windows\Fonts\msjh.ttc', r'C:\Windows\Fonts\mingliu.ttc'):
        try:
            FONT = ImageFont.truetype(fp, 22); break
        except Exception:
            continue
except Exception:
    pass


def header(text, width, bg):
    img = np.zeros((36, width, 3), np.uint8); img[:] = bg
    if FONT is None:
        return img
    im = Image.fromarray(img); ImageDraw.Draw(im).text((8, 5), text, font=FONT, fill=(255, 255, 255)); return np.asarray(im)


def tiles(arr, ids):
    t = [cv2.cvtColor(cv2.resize(np.asarray(arr[i, 0]), (160, 256), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR) for i in ids]
    rows = []
    for j in range(0, len(t), 6):
        line = []
        for x in t[j:j + 6]:
            line += [x, np.full((256, 4, 3), 255, np.uint8)]
        rows.append(np.concatenate(line, 1))
    return np.concatenate(rows, 0)


rr = tiles(arr0, rng.sample(ri, 12)); ss = tiles(sarr, rng.sample(si, 12))
Wl = rr.shape[1]
img = np.concatenate([header('上區（真實）：段 0 測試影像裡沒標旗標的板子（絕大多數是正常；隨機 12 片）', Wl, (120, 60, 20)), rr, np.full((14, Wl, 3), 90, np.uint8),
                      header('下區（模擬）：訓練用、轉成段 0 樣子的正常板子（隨機 12 片）', Wl, (30, 90, 30)), ss], 0)
ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 92])
out['jpg'] = base64.b64encode(buf.tobytes()).decode()
print(json.dumps(out, ensure_ascii=False))
