# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（GPU 推論約數分鐘），在 runs/det/eo_crack1600 訓練完成後。
# 高解析裂縫偵測器（EO、1600 訓練）的測試集檢查。只用測試影像推論與我們自己的預測，不讀任何標註。
#   推論：imgsz 1600，只取裂縫類，conf 0.01；每框只留最高分類別（argmax）與每類各自保留（multi-label）兩種。
#     框對到我們的模組框（IoU≥0.5）取每片模組的最高分。分數寫到 <ROOT>/runs/research_20261111/eo_crack1600_scores.json（不覆寫）。
#   三項檢查：
#     (1) v12 裡三個偵測器都同意（BdD）的 32 個裂縫，新模型抓到多少（基本能力）；
#     (2) 段 3 那片 G01 缺陷模組在 32 模組取景中還沒被判的 6 張影格，新模型在參考位置的分數；
#     (3) 新模型判、但 v12 沒有的裂縫：依航段與信心分布（段 0 是誤報風險區），以及有沒有其他偵測器支持。
import collections, json, os, pathlib, sys

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases'/'combo-b111890'/'src'))
os.environ.update(YOLO_CONFIG_DIR=str(ROOT/'cache/yolo'), TEMP=str(ROOT/'cache/tmp'), TMP=str(ROOT/'cache/tmp'))
OUT = ROOT/'runs'/'research_20261111'/'eo_crack1600_scores.json'
from shapely.strtree import STRtree
from spkit.eval.kit_metric import to_polygon

load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
det_eo = load(ROOT/'runs/submit/v5c/det_eo_base.json')['pred']
J = load(ROOT/'runs/research_20261110/joint_mc3_test_scores.json')['scores']['argmax']
V = load(ROOT/'runs/research_20261110/joint_mc3_variants.json')['scores']['EO_1600']['IoU>=0.5']
v5c = load(ROOT/'runs/submit/v5c/submission.json')
base = {(k, int(r['obj'])) for k, rows in load(ROOT/'runs/submit/v5c/pdet_eo_base.json').items() if k in det_eo for r in rows if r['p_det'] == 1.0}


def module_scores(results_by_key):
    out = {}
    for k, boxes in results_by_key.items():
        mods = [to_polygon(o['points']) for o in det_eo[k]]
        s = [0.0] * len(mods)
        valid = [(to_polygon(q), c) for q, c in boxes]
        valid = [(p, c) for p, c in valid if p is not None and p.area > 0]
        if valid and mods:
            tree = STRtree([m if m is not None else to_polygon([[0, 0], [0, 0], [0, 0], [0, 0]]) for m in mods])
            for pb, c in valid:
                for idx in tree.query(pb):
                    pm = mods[int(idx)]
                    if pm is None or not pm.intersects(pb):
                        continue
                    inter = pm.intersection(pb).area
                    if inter / (pm.area + pb.area - inter) >= 0.5:
                        s[int(idx)] = max(s[int(idx)], c)
        out[k] = s
    return out


if OUT.exists():
    scores = load(OUT)
else:
    from spkit.yolo_safe import patch_nms_time_limit
    patch_nms_time_limit()
    from ultralytics import YOLO
    from ultralytics.utils import nms as N
    from spkit.predict_obb import load_image_for_model
    model = YOLO(str(ROOT/'runs/det/eo_crack1600/weights/best.pt'))
    test_root = ROOT/'data/test/9_30_test_set'
    _inner = N.non_max_suppression
    scores = {}
    for mode in ('argmax', 'multilabel'):
        N.non_max_suppression = (lambda *a, **kw: _inner(*a, **{**kw, 'multi_label': True})) if mode == 'multilabel' else _inner
        raw = {}
        keys = sorted(det_eo)
        for s in range(0, len(keys), 2):  # 每次 2 張：和接續的 VLM 訓練（約 22 GB）同時跑時，顯存壓在約 3 GB
            chunk = keys[s:s + 2]
            imgs = [load_image_for_model(str(test_root/k), None) for k in chunk]
            for k, r in zip(chunk, model.predict(source=imgs, imgsz=1600, conf=0.01, iou=0.6, classes=[1], max_det=1000, verbose=False)):
                raw[k] = [] if r.obb is None or len(r.obb) == 0 else \
                    [(q.tolist(), float(c)) for q, c in zip(r.obb.xyxyxyxy.cpu().numpy(), r.obb.conf.cpu().numpy())]
        scores[mode] = module_scores(raw)
    N.non_max_suppression = _inner
    OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(json.dumps(scores), encoding='utf-8')

seg_of = {}
for sg in load(ROOT/'runs/explore/test_segments.json'):
    for fr in sg['frames']:
        seg_of[fr] = str(sg['seg']) if sg['seg'] < 8 else 'other'
seg = lambda k: seg_of.get(pathlib.Path(k).stem, '?')
existing = {(k, i) for k in det_eo for i, o in enumerate(v5c[k]) if o['label'] == 'crack'}
A = {(k, i) for k in det_eo for i, v in enumerate(J[k]) if v >= 0.25} - existing
removed10 = {(k, i) for k, i in existing if J[k][i] < 0.25 and V[k][i] < 0.25}
v12 = (existing | A) - removed10
tier = lambda k, i: ''.join(c for c, on in (('B', (k, i) in base), ('d', J[k][i] >= 0.25), ('D', V[k][i] >= 0.25)) if on) or '-'
report = {}
for mode in ('argmax', 'multilabel'):
    S = scores[mode]
    new = lambda k, i, t=0.25: S[k][i] >= t
    by_tier = collections.defaultdict(lambda: [0, 0])
    for k, i in v12:
        by_tier[tier(k, i)][0] += 1; by_tier[tier(k, i)][1] += new(k, i)
    seg3_missing = ['test_102', 'test_249', 'test_336', 'test_435', 'test_532', 'test_673']
    key_of = {pathlib.Path(k).stem: k for k in det_eo}
    g01 = {f: [round(S[key_of[f]][i], 3) for i in (17, 18, 19, 20) if i < len(S[key_of[f]])] for f in seg3_missing}
    extra = [(k, i) for k in det_eo for i, v in enumerate(S[k]) if v >= 0.25 and (k, i) not in v12]
    report[mode] = {
        'flags_ge_0.25': sum(new(k, i) for k in det_eo for i in range(len(S[k]))),
        'v12_tier_recall(n, flagged)': {t: v for t, v in sorted(by_tier.items())},
        'seg3_g01_missing_frames_scores_obj17-20': g01,
        'new_not_in_v12': {'n': len(extra), 'segments': dict(collections.Counter(seg(k) for k, _ in extra)),
                           'with_other_detector_support': sum(tier(k, i) != '-' for k, i in extra),
                           'conf_ge_0.7': sum(S[k][i] >= 0.7 for k, i in extra),
                           'supported_and_conf_ge_0.5': sorted(f'{pathlib.Path(k).stem}:{i}({tier(k, i)},{S[k][i]:.2f})'
                                                               for k, i in extra if tier(k, i) != '-' and S[k][i] >= 0.5)},
        'v12_not_flagged(score<0.25)': sorted(f'{pathlib.Path(k).stem}:{i}({tier(k, i)},{S[k][i]:.2f})' for k, i in v12 if not new(k, i))}
print(json.dumps(report, ensure_ascii=False, indent=1))
