# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（GPU 只做輕量偵測推論，約 200 張；其餘 CPU）。前面可加一行設定，例如
#   PER_GROUP = 8; MODS = ('IR', 'EO')
# 用「真實偵測器的輸出」驗證框的後處理（逐邊貼齊的第三步驗證）：
#   偵測器＝v5c 實際用的 ir_foldA／eo_foldA（只有 G04 沒進訓練，其他群是群組內，偵測框偏樂觀）。
#   後處理比較：不貼齊、現行貼齊（snap_quads，IR 加精修 1.5，即 v5c 灰階 IR 與 EO 的做法）、逐邊貼齊的幾種權重、
#   「只在四邊都朝外（孤立模組）時才用逐邊貼齊」。IR 另做偽彩色往返（模擬段 0）。官方計分，單一類別。
# 只讀訓練標註與影像，不讀任何測試標註；不寫任何檔案。
import collections, json, os, pathlib, random, sys, time
import numpy as np

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/edgesnap-20261112b'))
sys.path.insert(1, str(ROOT/'code_releases/combo-b111890/src'))
import edge_snap as ES  # noqa: E402
from spkit.predict_obb import run_inference, to_pred  # noqa: E402
from spkit.data.ironbow import IronbowLUT  # noqa: E402
from spkit.data.labelme import load_train_gt, frame_ids  # noqa: E402
from spkit.data.splits import load_groups  # noqa: E402
from spkit.eval.kit_metric import evaluate  # noqa: E402

PER_GROUP = globals().get('PER_GROUP', 8)
MODS = globals().get('MODS', ('IR', 'EO'))
GROUPS = {'IR': ('G01', 'G02', 'G03', 'G04', 'G05', 'G06', 'G08', 'G09', 'G12'), 'EO': ('G03', 'G04', 'G05', 'G08', 'G09', 'G10', 'G11', 'G12')}
WEIGHTS = {'IR': ROOT/'runs/det/ir_foldA/weights/best.pt', 'EO': ROOT/'runs/det/eo_foldA/weights/best.pt'}
OFF = {'IR': -0.25, 'EO': 0.0}
VARIANTS = {'edge_w1_m1': (1.0, 1.0), 'edge_w075_m1': (0.75, 1.0), 'edge_w05_m1': (0.5, 1.0), 'edge_w05_m05': (0.5, 0.5), 'edge_w0_m1': (0.0, 1.0)}
rng = random.Random(0)
lut = IronbowLUT.load(str(ROOT/'data/derived/ironbow_lut.json'))
train_root = ROOT/'data/train/9_16_train_set/train'
groups = load_groups(str(ROOT/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))


def f1(gt_by, pred_by):
    pc = evaluate(gt_by, pred_by, keys=list(gt_by)).per_class['solar_panel']
    return round(pc['F1'], 4)


HYB = {'IR': (0.5, 0.5), 'EO': (0.5, 1.0)}


def hybrid(img, quads, mod):
    """孤立模組（四邊都朝外且貼齊成功）用完全貼齊；其他（密集陣列）用 HYB 的權重。"""
    full, info = ES.edge_snap(img, quads, outer_offset=OFF[mod], outer_weight=1.0, midline_weight=1.0)
    wo, wm = HYB[mod]
    part, _ = ES.edge_snap(img, quads, outer_offset=OFF[mod], outer_weight=wo, midline_weight=wm)
    return [a if (inf['edges'] == 'oooo' and inf['status'] == 'snapped') else b for a, b, inf in zip(full, part, info)]


for mod in MODS:
    have = set(frame_ids(str(train_root), mod))
    frames, grp = [], {}
    for g in GROUPS[mod]:
        frs = sorted(f for f, gg in groups.items() if gg == g and f in have); rng.shuffle(frs)
        for f in frs[:PER_GROUP]:
            frames.append(f); grp[f] = g
    gt_raw = load_train_gt(str(train_root), frames=frames, modalities=(mod,))
    gt = {k: [{'label': 'solar_panel', 'points': o['points']} for o in v] for k, v in gt_raw.items()}
    path_of = {k: str(train_root/mod/'image'/pathlib.Path(k).name) for k in gt}
    key_of = {p: k for k, p in path_of.items()}
    for sim in ((False, True) if mod == 'IR' else (False,)):
        t0 = time.time()
        raw = run_inference(str(WEIGHTS[mod]), list(path_of.values()), 1280, lut if mod == 'IR' else None, batch=8, conf=0.05, iou=0.6, simulate=sim)
        base = to_pred(raw, 0.3, snap=False, use_contour=True, refine=0.0, snap_colored=True, small_frac=0.2)
        cur = to_pred(raw, 0.3, snap=True, use_contour=True, refine=1.5 if mod == 'IR' else 0.0, snap_colored=True, small_frac=0.2)
        preds = {'none': {}, 'snap_current': {}, 'edge_isolated_only': {}, 'hybrid': {}, 'hybrid_on_current': {}, **{v: {} for v in VARIANTS}}
        n_boxes = collections.Counter()
        for p, d in raw.items():
            k = key_of[p]; img = d['img']
            quads = [np.asarray(o['points'], np.float64) for o in base[p]]
            preds['none'][k] = base[p]; preds['snap_current'][k] = cur[p]
            n_boxes['none'] += len(base[p]); n_boxes['snap_current'] += len(cur[p])
            for name, src_q in (('hybrid', quads), ('hybrid_on_current', [np.asarray(o['points'], np.float64) for o in cur[p]])):
                preds[name][k] = [{'label': 'solar_panel', 'points': np.asarray(q).tolist()} for q in hybrid(img, src_q, mod)]
            for v, (wo, wm) in VARIANTS.items():
                out, info = ES.edge_snap(img, quads, outer_offset=OFF[mod], outer_weight=wo, midline_weight=wm)
                preds[v][k] = [{'label': 'solar_panel', 'points': np.asarray(q).tolist()} for q in out]
                if v == 'edge_w1_m1':
                    iso = [o if inf['edges'] == 'oooo' and inf['status'] == 'snapped' else q for o, q, inf in zip(out, quads, info)]
                    preds['edge_isolated_only'][k] = [{'label': 'solar_panel', 'points': np.asarray(q).tolist()} for q in iso]
        res = {'all': {m: f1(gt, pr) for m, pr in preds.items()},
               'by_group': {g: {m: f1({k: gt[k] for k in gt if grp[pathlib.Path(k).stem] == g},
                                      {k: pr[k] for k in pr if grp[pathlib.Path(k).stem] == g})
                                for m, pr in preds.items() if m in ('none', 'snap_current', 'edge_w1_m1', 'edge_w05_m05', 'hybrid', 'hybrid_on_current')}
                            for g in GROUPS[mod]},
               'n_gt': sum(len(v) for v in gt.values()), 'n_pred': dict(n_boxes), 'sec': round(time.time() - t0)}
        print(json.dumps({f'{mod}:{"roundtrip" if sim else "raw"}': res}), flush=True)
