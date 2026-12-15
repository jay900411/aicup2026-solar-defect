# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（GPU：偵測推論；其餘 CPU）。前面可加一行設定，例如
#   PER_GROUP = 6; MOD = 'EO'
# 陣列網格擬合（src/spkit/post/lattice_fit.py）的離線驗證：訓練集各群組抽影格，真實偵測器（fold A；G04 沒看過）出框，
#   比較 不處理／混合逐邊貼齊（現行）／網格擬合／先網格再貼齊／先貼齊再網格，官方計分單一類別；
#   另做合成檢查：真標註角點加抖動（短邊 3%）後網格擬合，看能不能拉回。只讀訓練標註與影像，不讀任何測試標註；不寫結果檔。
import json, os, pathlib, random, sys, time
import numpy as np
import cv2

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/lattice-20261113a'))
sys.path.insert(1, str(ROOT/'code_releases/edgesnap-20261112b'))
sys.path.insert(2, str(ROOT/'code_releases/combo-b111890/src'))
import lattice_fit as LF  # noqa: E402
import edge_snap as ES  # noqa: E402
from spkit.predict_obb import run_inference, to_pred  # noqa: E402
from spkit.data.labelme import load_train_gt, frame_ids  # noqa: E402
from spkit.data.splits import load_groups  # noqa: E402
from spkit.eval.kit_metric import evaluate  # noqa: E402

PER_GROUP = globals().get('PER_GROUP', 6); MOD = globals().get('MOD', 'EO')
GROUPS = {'EO': ('G03', 'G04', 'G05', 'G08', 'G09', 'G10', 'G11', 'G12'), 'IR': ('G01', 'G02', 'G03', 'G04', 'G05', 'G06', 'G08', 'G09', 'G12')}[MOD]
WEIGHTS = ROOT/('runs/det/eo_foldA/weights/best.pt' if MOD == 'EO' else 'runs/det/ir_foldA/weights/best.pt')
OFF = {'IR': -0.25, 'EO': 0.0}[MOD]; HYB = {'IR': (0.5, 0.5), 'EO': (0.5, 1.0)}[MOD]
rng = random.Random(0); nrng = np.random.default_rng(0)
train_root = ROOT/'data/train/9_16_train_set/train'
groups = load_groups(str(ROOT/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
have = set(frame_ids(str(train_root), MOD))
frames, grp = [], {}
for g in GROUPS:
    frs = sorted(f for f, gg in groups.items() if gg == g and f in have); rng.shuffle(frs)
    for f in frs[:PER_GROUP]:
        frames.append(f); grp[f] = g
gt_raw = load_train_gt(str(train_root), frames=frames, modalities=(MOD,))
gt = {k: [{'label': 'solar_panel', 'points': o['points']} for o in v] for k, v in gt_raw.items()}
path_of = {k: str(train_root/MOD/'image'/pathlib.Path(k).name) for k in gt}
key_of = {p: k for k, p in path_of.items()}


def hybrid(img, quads):
    full, info = ES.edge_snap(img, quads, outer_offset=OFF, outer_weight=1.0, midline_weight=1.0)
    part, _ = ES.edge_snap(img, quads, outer_offset=OFF, outer_weight=HYB[0], midline_weight=HYB[1])
    return [a if (inf['edges'] == 'oooo' and inf['status'] == 'snapped') else b for a, b, inf in zip(full, part, info)]


def f1(gt_by, pred_by):
    return round(evaluate(gt_by, pred_by, keys=list(gt_by)).per_class['solar_panel']['F1'], 4)


t0 = time.time()
raw = run_inference(str(WEIGHTS), list(path_of.values()), 1280, None, batch=8, conf=0.05, iou=0.6, simulate=False)
base = to_pred(raw, 0.3, snap=False, use_contour=True, refine=0.0, snap_colored=True, small_frac=0.2)
methods = ('none', 'hybrid', 'lattice', 'lattice_then_hybrid', 'hybrid_then_lattice')
preds = {m: {} for m in methods}; stats = {'lattice': [], 'hybrid_then_lattice': []}
synth = {'jitter': {}, 'jitter_lattice': {}}
for p, d in raw.items():
    k = key_of[p]; img = cv2.imread(p, cv2.IMREAD_COLOR)
    quads = [np.asarray(o['points'], np.float64) for o in base[p]]
    lq, li = LF.lattice_fit(quads); stats['lattice'].append(li)
    hq = hybrid(img, quads)
    hl, hli = LF.lattice_fit(hq); stats['hybrid_then_lattice'].append(hli)
    res = {'none': quads, 'hybrid': hq, 'lattice': lq, 'lattice_then_hybrid': hybrid(img, lq), 'hybrid_then_lattice': hl}
    for m, ql in res.items():
        preds[m][k] = [{'label': 'solar_panel', 'points': np.asarray(q, np.float64).tolist()} for q in ql]
    gq = [np.asarray(o['points'], np.float64) for o in gt[k] if len(o['points']) == 4]
    jit = []
    for q in gq:
        s = min(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1]))
        jit.append(q + nrng.normal(0, 0.03 * s, q.shape))
    jl, _ = LF.lattice_fit(jit)
    synth['jitter'][k] = [{'label': 'solar_panel', 'points': q.tolist()} for q in jit]
    synth['jitter_lattice'][k] = [{'label': 'solar_panel', 'points': np.asarray(q).tolist()} for q in jl]
agg = lambda L: {kk: int(sum(x[kk] for x in L)) for kk in ('arrays', 'fitted_modules', 'kept_moved', 'irregular_arrays')}
out = {'mod': MOD, 'frames': len(gt), 'sec': round(time.time() - t0),
       'all': {m: f1(gt, preds[m]) for m in methods},
       'by_group': {g: {m: f1({k: gt[k] for k in gt if grp[pathlib.Path(k).stem] == g},
                              {k: v for k, v in preds[m].items() if grp[pathlib.Path(k).stem] == g}) for m in methods} for g in GROUPS},
       'lattice_stats': {m: agg(v) for m, v in stats.items()},
       'synthetic_gt_jitter_3pct': {m: f1(gt, synth[m]) for m in synth}}
print('LATTICE_VALIDATE', json.dumps(out, ensure_ascii=False))
