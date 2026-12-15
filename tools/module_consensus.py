# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（GPU 推論約 2–3 分鐘）。
# 模組框的三方比對（任務 #35 第一步）：我們現用的模組框（v5c 的 EO／IR 偵測與後處理）、強配方合併偵測器 joint_mc3 的 solar_panel 類、
# 官方 baseline 的框（水平框，只用來判斷「有沒有模組」）。逐張影像：
#   ours↔joint 以 IoU≥0.5 一對一配對；未配對的再看 baseline 有沒有支持（中心落在 baseline 框內）。
#   回報：我們漏掉但另兩者都看到的模組（可能的漏抓）、只有我們有而另兩者都沒有的（可能的誤報）、配對框的 IoU 分布，依模態與航段。
# 只用測試影像推論與我們自己的預測，不讀任何標註。joint 的推論結果寫到 <ROOT>/runs/research_20261111/joint_mc3_panels.json（不覆寫）。
import collections, json, os, pathlib, statistics, sys

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases'/'combo-b111890'/'src'))
os.environ.update(YOLO_CONFIG_DIR=str(ROOT/'cache/yolo'), TEMP=str(ROOT/'cache/tmp'), TMP=str(ROOT/'cache/tmp'))
OUT = ROOT/'runs'/'research_20261111'/'joint_mc3_panels.json'
from shapely.geometry import Point
from shapely.strtree import STRtree
from spkit.eval.kit_metric import to_polygon

load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
det = {'EO': load(ROOT/'runs/submit/v5c/det_eo_base.json')['pred'], 'IR': load(ROOT/'runs/submit/v5c/det_ir.json')['pred']}
base = load(ROOT/'runs/baseline_ref/submission.json')
if OUT.exists():
    joint = load(OUT)
else:
    from spkit.yolo_safe import patch_nms_time_limit
    patch_nms_time_limit()
    from ultralytics import YOLO
    from spkit.predict_obb import load_image_for_model
    from spkit.data.ironbow import IronbowLUT
    lut = IronbowLUT.load(str(ROOT/'data/derived/ironbow_lut.json'))
    model = YOLO(str(ROOT/'runs/det/joint_mc3/weights/best.pt'))
    test_root = ROOT/'data/test/9_30_test_set'
    joint = {}
    for mod in ('EO', 'IR'):
        keys = sorted(det[mod])
        for s in range(0, len(keys), 8):
            chunk = keys[s:s + 8]
            imgs = [load_image_for_model(str(test_root/k), lut if mod == 'IR' else None) for k in chunk]
            for k, r in zip(chunk, model.predict(source=imgs, imgsz=1280, conf=0.25, iou=0.6, classes=[0], max_det=1000, verbose=False)):
                joint[k] = [] if r.obb is None or len(r.obb) == 0 else \
                    [{'points': [[round(float(x), 1), round(float(y), 1)] for x, y in q], 'conf': round(float(c), 4)}
                     for q, c in zip(r.obb.xyxyxyxy.cpu().numpy(), r.obb.conf.cpu().numpy())]
    OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(json.dumps(joint), encoding='utf-8')
seg_of = {}
for sg in load(ROOT/'runs/explore/test_segments.json'):
    for fr in sg['frames']:
        seg_of[fr] = str(sg['seg']) if sg['seg'] < 4 else 'other'
stat = collections.defaultdict(collections.Counter); ious = collections.defaultdict(list)
for mod in ('EO', 'IR'):
    for k, objs in det[mod].items():
        grp = f"{mod}|seg{seg_of.get(pathlib.Path(k).stem, '?')}"
        po = [to_polygon(o['points']) for o in objs]; pj = [to_polygon(o['points']) for o in joint.get(k, [])]
        pb = [to_polygon(o['points']) for o in base.get(k, [])]
        po = [p for p in po if p is not None]; pj = [p for p in pj if p is not None]; pb = [p for p in pb if p is not None]
        cands = []
        if po and pj:
            tree = STRtree(pj)
            for i, p in enumerate(po):
                for j in tree.query(p, predicate='intersects'):
                    inter = p.intersection(pj[int(j)]).area; u = p.area + pj[int(j)].area - inter
                    if u > 0 and inter / u >= 0.5:
                        cands.append((-inter / u, i, int(j)))
        cands.sort(); used_o, used_j = set(), set()
        for niou, i, j in cands:
            if i in used_o or j in used_j:
                continue
            used_o.add(i); used_j.add(j); ious[grp].append(-niou)
        btree = STRtree(pb) if pb else None
        supported = lambda p: bool(btree) and any(pb[int(x)].contains(Point(p.centroid.x, p.centroid.y)) for x in btree.query(p.centroid))
        o_only = [p for i, p in enumerate(po) if i not in used_o]; j_only = [p for j, p in enumerate(pj) if j not in used_j]
        c = stat[grp]
        c['ours'] += len(po); c['joint'] += len(pj); c['baseline'] += len(pb); c['matched'] += len(used_o)
        c['ours_only'] += len(o_only); c['ours_only_no_baseline'] += sum(not supported(p) for p in o_only)
        c['joint_only'] += len(j_only); c['joint_only_with_baseline'] += sum(supported(p) for p in j_only)
        c['images'] += 1
out = {}
for grp in sorted(stat):
    v = ious[grp]
    out[grp] = dict(stat[grp], iou_median=round(statistics.median(v), 3) if v else None,
                    iou_p10=round(sorted(v)[len(v) // 10], 3) if v else None)
print(json.dumps(out, ensure_ascii=False, indent=1))
