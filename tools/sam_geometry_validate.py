# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（GPU：偵測推論＋SAM2；約幾十張影像）。前面可加一行設定，例如
#   PER_GROUP = 6; MOD = 'EO'; TILE = 1024
# 路線圖 M4：以偵測框為提示的 SAM2 精修模組框（文獻：box-prompted SAM2 在光電面板上分割佳，arXiv 2408.06970）。
#   偵測器＝v5c 實際用的 eo_foldA（G04 保留，其餘群組內）。EO 影像大，SAM 內部會縮到 1024，所以切成 TILE 大小的
#   重疊小塊，每個框交給「框中心最靠近小塊中心」的那一塊，提示用框的外接矩形；遮罩取最小外接旋轉矩形當四邊形。
#   比較：不貼齊、現行貼齊、混合逐邊貼齊、SAM2、SAM2 的框再做混合逐邊貼齊。官方計分，單一類別。
# 權重下載到 <ROOT>/cache/weights（D: 槽）。只讀訓練標註與影像，不讀任何測試標註；不寫結果檔。
import collections, json, os, pathlib, random, sys, time
import numpy as np
import cv2

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/edgesnap-20261112b'))
sys.path.insert(1, str(ROOT/'code_releases/combo-b111890/src'))
import edge_snap as ES  # noqa: E402
from spkit.predict_obb import run_inference, to_pred  # noqa: E402
from spkit.data.labelme import load_train_gt, frame_ids  # noqa: E402
from spkit.data.splits import load_groups  # noqa: E402
from spkit.eval.kit_metric import evaluate  # noqa: E402

PER_GROUP = globals().get('PER_GROUP', 6); MOD = globals().get('MOD', 'EO'); TILE = globals().get('TILE', 1024)
GROUPS = {'EO': ('G03', 'G04', 'G05', 'G08', 'G09', 'G10', 'G11', 'G12'), 'IR': ('G01', 'G02', 'G03', 'G04', 'G05', 'G06', 'G08', 'G09', 'G12')}[MOD]
WEIGHTS = ROOT/('runs/det/eo_foldA/weights/best.pt' if MOD == 'EO' else 'runs/det/ir_foldA/weights/best.pt')
OFF = {'IR': -0.25, 'EO': 0.0}[MOD]; HYB = {'IR': (0.5, 0.5), 'EO': (0.5, 1.0)}[MOD]
wdir = ROOT/'cache/weights'; wdir.mkdir(parents=True, exist_ok=True)
sam_w = wdir/'sam2.1_b.pt'
from ultralytics import SAM  # noqa: E402
from ultralytics.utils.downloads import attempt_download_asset  # noqa: E402
if not sam_w.exists():
    attempt_download_asset(str(sam_w))
sam = SAM(str(sam_w))
rng = random.Random(0)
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


def sam_quads(img, quads):
    H, W = img.shape[:2]
    out = [np.asarray(q, np.float64) for q in quads]
    if not quads:
        return out
    cents = np.array([np.asarray(q).mean(0) for q in quads])
    xs = list(range(0, max(W - TILE, 0) + 1, TILE * 3 // 4)) or [0]
    ys = list(range(0, max(H - TILE, 0) + 1, TILE * 3 // 4)) or [0]
    if xs[-1] + TILE < W:
        xs.append(W - TILE)
    if ys[-1] + TILE < H:
        ys.append(H - TILE)
    tiles = [(x, y) for y in ys for x in xs]
    tc = np.array([[x + min(TILE, W) / 2, y + min(TILE, H) / 2] for x, y in tiles])
    owner = np.argmin(((cents[:, None, :] - tc[None]) ** 2).sum(-1), 1)
    for t, (x0, y0) in enumerate(tiles):
        idx = [i for i in range(len(quads)) if owner[i] == t]
        if not idx:
            continue
        sub = img[y0:y0 + TILE, x0:x0 + TILE]
        boxes = []
        for i in idx:
            q = np.asarray(quads[i], np.float64) - (x0, y0)
            boxes.append([float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())])
        res = sam(sub, bboxes=boxes, verbose=False)
        if not res or res[0].masks is None:
            continue
        masks = res[0].masks.data.cpu().numpy() > 0.5
        for i, m in zip(idx, masks):
            ysx = np.argwhere(m)
            if len(ysx) < 20:
                continue
            pts = ysx[:, ::-1].astype(np.float32)
            q = cv2.boxPoints(cv2.minAreaRect(pts)) + np.array([x0, y0], np.float32)
            area0 = abs(cv2.contourArea(np.asarray(quads[i], np.float32))); area1 = abs(cv2.contourArea(q))
            if 0.6 <= area1 / max(area0, 1e-6) <= 1.6:
                out[i] = q.astype(np.float64)
    return out


def f1(gt_by, pred_by):
    pc = evaluate(gt_by, pred_by, keys=list(gt_by)).per_class['solar_panel']
    return round(pc['F1'], 4)


t0 = time.time()
raw = run_inference(str(WEIGHTS), list(path_of.values()), 1280, None, batch=8, conf=0.05, iou=0.6, simulate=False)
base = to_pred(raw, 0.3, snap=False, use_contour=True, refine=0.0, snap_colored=True, small_frac=0.2)
cur = to_pred(raw, 0.3, snap=True, use_contour=True, refine=0.0, snap_colored=True, small_frac=0.2)
methods = ('none', 'snap_current', 'hybrid', 'sam', 'sam_then_hybrid')
preds = {m: {} for m in methods}
shapes = []
for p, d in raw.items():
    k = key_of[p]; img = cv2.imread(p, cv2.IMREAD_COLOR); shapes.append(img.shape[:2])
    quads = [np.asarray(o['points'], np.float64) for o in base[p]]
    sq = sam_quads(img, quads)
    res = {'none': quads, 'snap_current': [np.asarray(o['points']) for o in cur[p]], 'hybrid': hybrid(img, quads), 'sam': sq,
           'sam_then_hybrid': hybrid(img, sq)}
    for m, ql in res.items():
        preds[m][k] = [{'label': 'solar_panel', 'points': np.asarray(q, np.float64).tolist()} for q in ql]
out = {'mod': MOD, 'frames': len(gt), 'image_shape_example': list(shapes[0]) if shapes else None, 'sec': round(time.time() - t0),
       'all': {m: f1(gt, preds[m]) for m in methods},
       'by_group': {g: {m: f1({k: gt[k] for k in gt if grp[pathlib.Path(k).stem] == g}, {k: v for k, v in preds[m].items() if grp[pathlib.Path(k).stem] == g})
                        for m in methods} for g in GROUPS}}
print(json.dumps(out, ensure_ascii=False, indent=1))
