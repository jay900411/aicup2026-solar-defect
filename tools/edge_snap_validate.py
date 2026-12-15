# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行（只用 CPU）。前面可加一行設定，例如
#   PER_GROUP = 8; MODS = ('IR',); SCALES = (1.0, 0.5)
# 逐邊貼齊（src/spkit/post/edge_snap.py）的離線驗證（第二版，11/12）：
#   A. 段 0「量到的偏差」：對現用（不貼齊）的段 0 框，量每條朝外邊到塗黑邊界的距離（正＝邊界在框外），
#      以模組短邊正規化，分長邊／短邊，拆成每張影像的系統偏差與逐邊殘差。
#   B. 邊界本身的誤差：訓練集密集陣列以標註框當輸入，量同樣的距離（＝邊界相對標註邊）。每群的平均與標準差，
#      以及「標註框當輸入時貼齊後的分數」（上限）。
#   → 段 0 偵測誤差＝量到的偏差扣掉邊界誤差：偏差相減，標準差以平方差開根號。
#   C. 用推得的段 0 偵測誤差（乘上 SCALES）劣化訓練集密集陣列的標註框，比較：不貼齊、現行貼齊（IR 加精修）、
#      逐邊貼齊的幾種權重（外緣邊／內部邊往量到位置移動的比例）。官方計分，單一類別。
# 只讀訓練標註、測試影像與我們自己的預測，不讀任何測試標註；不寫任何檔案。
import collections, json, os, pathlib, random, sys
import cv2
import numpy as np

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/(globals().get('ES_DIR') or 'code_releases/edgesnap-20261112b')))
sys.path.insert(1, str(ROOT/'code_releases/combo-b111890/src'))
import edge_snap as ES  # noqa: E402
from spkit.post.mask_snap import snap_quads, refine_quads  # noqa: E402
from spkit.data.ironbow import IronbowLUT  # noqa: E402
from spkit.data.labelme import load_train_gt, frame_ids  # noqa: E402
from spkit.data.splits import load_groups  # noqa: E402
from spkit.eval.kit_metric import evaluate  # noqa: E402

PER_GROUP = globals().get('PER_GROUP', 8)
MODS = globals().get('MODS', ('IR', 'EO'))
SCALES = globals().get('SCALES', (1.0, 0.5))
OFF = {'IR': -0.25, 'EO': 0.0}  # 第一版 B 步掃出的像素慣例
VARIANTS = {'edge_w1_m1': (1.0, 1.0), 'edge_w075_m1': (0.75, 1.0), 'edge_w05_m1': (0.5, 1.0), 'edge_w05_m05': (0.5, 0.5),
            'edge_w0_m1': (0.0, 1.0)}
rng = random.Random(0); nrng = np.random.default_rng(0)
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
lut = IronbowLUT.load(str(ROOT/'data/derived/ironbow_lut.json'))
out = {}


def edge_offsets(q, maskf):
    fr = ES._edge_frames(q)
    if fr is None:
        return []
    Ls = [f[4] for f in fr]; short = min(Ls); R = max(3.0, 0.12 * short); meanL = float(np.mean(Ls))
    res = []
    for (a, b, u, n, L, mid) in fr:
        ft, fs, K, _ = ES._probe(maskf, a, b, n, R, 0.25)
        if len(ft) / K >= 0.6:
            al, be, _ = ES._robust_fit(ft, fs, L)
            res.append(('long' if L > meanL else 'short', (al + be / 2) / short))
    return res


def maskf_of(img, quads):
    m = ES.nonblack_mask(img)
    med = float(np.median([abs(cv2.contourArea(np.asarray(q, np.float32))) for q in quads])) if quads else 100.0
    return ES.fill_small_holes(m, 0.02 * med).astype(np.float32)


def split_stats(per_frame):
    bias = {t: [] for t in ('long', 'short')}; resid = {t: [] for t in ('long', 'short')}
    for d in per_frame.values():
        for t, v in d.items():
            if len(v) >= 3:
                mu = float(np.median(v)); bias[t].append(mu); resid[t] += [x - mu for x in v]
    return {t: {'bias_median': float(np.median(bias[t])) if bias[t] else 0.0, 'bias_std': float(np.std(bias[t])) if bias[t] else 0.0,
                'resid_std': float(np.std(resid[t])) if resid[t] else 0.0, 'n': len(resid[t])} for t in bias}


# ---------- A ----------
det = load(ROOT/'runs/submit/v5c/det_ir.json')['pred']
seg0 = sorted(load(ROOT/'runs/selftrain_seg0_r2/summary.json')['fold_of_frame'])
test_root = ROOT/'data/test/9_30_test_set'
pfA = collections.defaultdict(lambda: collections.defaultdict(list))
for k in seg0:
    g = lut.to_gray(cv2.imread(str(test_root/k), cv2.IMREAD_COLOR))
    quads = [np.asarray(o['points'], np.float64) for o in det[k] if len(o['points']) == 4]
    mf = maskf_of(g, quads)
    for q in quads:
        for t, o in edge_offsets(q, mf):
            pfA[k][t].append(o)
A = split_stats(pfA)
out['A_seg0_measured'] = {t: {kk: round(v, 4) if isinstance(v, float) else v for kk, v in d.items()} for t, d in A.items()}
print(json.dumps({'A': out['A_seg0_measured']}), flush=True)

# ---------- 訓練集 ----------
train_root = ROOT/'data/train/9_16_train_set/train'
groups = load_groups(str(ROOT/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
DENSE = {'IR': ('G01', 'G02', 'G03', 'G05', 'G06', 'G08', 'G09', 'G12'), 'EO': ('G03', 'G05', 'G08', 'G09', 'G10', 'G11', 'G12')}
samples = []
for mod in MODS:
    have = set(frame_ids(str(train_root), mod))
    for gname in DENSE[mod]:
        frs = sorted(f for f, g in groups.items() if g == gname and f in have); rng.shuffle(frs)
        gt = load_train_gt(str(train_root), frames=frs[:PER_GROUP], modalities=(mod,))
        for k, objs in gt.items():
            img = cv2.imread(str(train_root/mod/'image'/pathlib.Path(k).name), cv2.IMREAD_COLOR)
            if img is None or not objs:
                continue
            var = {'raw': img}
            if mod == 'IR':
                var['roundtrip'] = cv2.cvtColor(lut.to_gray(lut.colorize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 90)), cv2.COLOR_GRAY2BGR)
            samples.append((mod, gname, k, var, [{'label': 'solar_panel', 'points': o['points']} for o in objs]))


def as_quad(pts):
    p = np.asarray(pts, np.float64)
    return p if p.shape == (4, 2) else cv2.boxPoints(cv2.minAreaRect(p.astype(np.float32))).astype(np.float64)


def f1(gt_by, pred_by):
    pc = evaluate(gt_by, pred_by, keys=list(gt_by)).per_class['solar_panel']
    return round(pc['F1'], 4)


# ---------- B ----------
Bstats, Bceil = {}, {}
for mod in MODS:
    for vname in (('raw', 'roundtrip') if mod == 'IR' else ('raw',)):
        pf = collections.defaultdict(lambda: collections.defaultdict(list)); ceil = collections.defaultdict(dict); gtg = collections.defaultdict(dict)
        for (_, gname, k, var, objs) in [s for s in samples if s[0] == mod]:
            qs = [as_quad(o['points']) for o in objs]
            mf = maskf_of(var[vname], qs)
            for q in qs:
                for t, o in edge_offsets(q, mf):
                    pf[(gname, k)][t].append(o)
            snapped, _ = ES.edge_snap(var[vname], qs, outer_offset=OFF[mod])
            ceil[gname][k] = [{'label': 'solar_panel', 'points': q.tolist()} for q in snapped]; gtg[gname][k] = objs
        Bstats[f'{mod}:{vname}'] = split_stats(pf)
        byg = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
        for (gname, k), d in pf.items():
            for t, v in d.items():
                byg[gname][k][t] = v
        Bceil[f'{mod}:{vname}'] = {g: {'ceiling_F1': f1(gtg[g], ceil[g]), **{t: [round(v['bias_median'], 4), round(v['resid_std'], 4)]
                                                                           for t, v in split_stats(byg[g]).items()}} for g in ceil}
        print(json.dumps({f'B:{mod}:{vname}': {'all': {t: {kk: round(v, 4) if isinstance(v, float) else v for kk, v in d.items()}
                                                        for t, d in Bstats[f'{mod}:{vname}'].items()}, 'by_group': Bceil[f'{mod}:{vname}']}}), flush=True)

# 段 0 偵測誤差：以 IR 往返（最接近段 0 偽彩色）的邊界誤差扣除
ref = Bstats.get('IR:roundtrip') or Bstats.get('IR:raw')
DET = {}
for t in ('long', 'short'):
    b = A[t]['bias_median'] - (ref[t]['bias_median'] if ref else 0.0)
    s = float(np.sqrt(max(A[t]['resid_std'] ** 2 - (ref[t]['resid_std'] ** 2 if ref else 0.0), (0.3 * A[t]['resid_std']) ** 2)))
    DET[t] = {'bias': b, 'frame_std': A[t]['bias_std'], 'edge_std': s}
out['seg0_detector_error'] = {t: {kk: round(v, 4) for kk, v in d.items()} for t, d in DET.items()}
print(json.dumps({'seg0_detector_error_over_short': out['seg0_detector_error']}), flush=True)


def degrade(q, fb, scale):
    fr = ES._edge_frames(q)
    if fr is None:
        return q.copy()
    Ls = [f[4] for f in fr]; short = min(Ls); meanL = float(np.mean(Ls))
    lines = []
    for (a, b, u, n, L, mid) in fr:
        t = 'long' if L > meanL else 'short'
        e = -(fb[t] + nrng.normal(0.0, DET[t]['edge_std'])) * short * scale  # 偵測邊相對標註邊往外的位移
        lines.append((a + e * n, u))
    newq = []
    for j in range(4):
        p = ES._intersect(lines[j - 1][0], lines[j - 1][1], lines[j][0], lines[j][1])
        newq.append(q[j] if p is None else p)
    return np.asarray(newq, np.float64)


# ---------- C ----------
for scale in SCALES:
    for mod in MODS:
        for vname in (('raw', 'roundtrip') if mod == 'IR' else ('raw',)):
            S = [s for s in samples if s[0] == mod]
            gt_by = {s[2]: s[4] for s in S}
            methods = ['none', 'snap_current'] + list(VARIANTS)
            preds = {m: {} for m in methods}; byg = collections.defaultdict(lambda: {m: {} for m in methods}); gbyg = collections.defaultdict(dict)
            for (_, gname, k, var, objs) in S:
                img = var[vname]
                fb = {t: DET[t]['bias'] + nrng.normal(0.0, DET[t]['frame_std']) for t in ('long', 'short')}
                qs = [degrade(as_quad(o['points']), fb, scale) for o in objs]
                sq, _ = snap_quads(img, qs, use_contour=True)
                if mod == 'IR' and sq:
                    sq = refine_quads(img, sq, radius=1.5)
                res = {'none': qs, 'snap_current': sq}
                for name, (wo, wm) in VARIANTS.items():
                    res[name] = ES.edge_snap(img, qs, outer_offset=OFF[mod], outer_weight=wo, midline_weight=wm)[0]
                for m, ql in res.items():
                    preds[m][k] = [{'label': 'solar_panel', 'points': np.asarray(q, np.float64).tolist()} for q in ql]
                    byg[gname][m][k] = preds[m][k]
                gbyg[gname][k] = objs
            key = f'C:scale{scale}:{mod}:{vname}'
            out[key] = {'all': {m: f1(gt_by, preds[m]) for m in methods},
                        'by_group': {g: {m: f1(gbyg[g], d[m]) for m in ('none', 'snap_current', 'edge_w1_m1', 'edge_w05_m1')} for g, d in byg.items()}}
            print(json.dumps({key: out[key]}), flush=True)
