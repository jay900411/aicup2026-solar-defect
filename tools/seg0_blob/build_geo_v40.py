# 本機：組 geo_v40_stage1_run.py（經 stdin 送 5090，GPU 只做偵測推論；只讀測試影像與自家預測，不讀標註）。
# 多偵測器版的 IR 框平均（延伸 v38c：段 0 雙偵測器平均＋偏差校正 → 公開 +0.000225）：
#   沿用 tools/geometry_v26_ir.py 的前半段（重建 v5c 輸入框、翻轉推論、配對規則 IoU≥0.5、hyb 貼齊）；
#   主程式改成：主偵測器 3 個翻轉＋其他每個 IR 偵測器 4 個方向，對每個輸入框存「每個偵測器配到的框的角點平均」（未貼齊）與配到幾個。
#   之後的偏差校正、組合、貼齊、黑區關卡在第二步做，不用重跑推論。
import ast, pathlib
J = pathlib.Path(__file__).resolve().parent
W = pathlib.Path(__file__).resolve().parents[2]
src = (W / 'tools/geometry_v26_ir.py').read_text(encoding='utf-8')
head = src.split('OUT_DIR.mkdir(parents=True)\n')[0]
head = head.replace("OUT_DIR = ROOT/globals().get('OUT_DIR', 'runs/geometry_v26_ir'); LIMIT = globals().get('LIMIT', 0)",
                    "OUT_DIR = ROOT/globals().get('OUT_DIR', 'runs/geometry_v40_ir'); LIMIT = globals().get('LIMIT', 0)")
main = r'''
OUT_DIR.mkdir(parents=True)
from spkit.yolo_safe import patch_nms_time_limit  # noqa: E402
patch_nms_time_limit()
from ultralytics import YOLO  # noqa: E402
doc = load(ROOT/'runs/submit/v5c/det_ir.json'); meta = doc['meta']
primary = YOLO(meta['weights'])
DETS = [('ir_all', 1280), ('ir_all_mc', 1280), ('ir_foldA', 1280), ('ir_foldD_b2', 1280), ('ir_foldE_b2', 1280), ('ir_foldD_st', 1280), ('ir_foldD_hr1920', 1920)]
pw = str(pathlib.Path(meta['weights']).resolve()).lower()
models = []
for name, sz in DETS:
    p = ROOT/'runs/det'/name/'weights/best.pt'
    if str(p.resolve()).lower() == pw:
        continue
    models.append((name, sz, YOLO(str(p))))
keys = sorted(doc['pred']); keys = keys[:LIMIT] if LIMIT else keys
res = {}; mism = 0; t0 = time.time(); n_obj = 0


def per_det(inputs, views):
    refined, n_match = tta_refine(inputs, views)
    out = []
    for q, r, m in zip(inputs, refined, n_match):
        if m == 0:
            out.append(None)
        else:  # tta_refine 平均的是「輸入框＋配到的框」；拿掉輸入框，只留這個偵測器自己的平均
            out.append(((np.asarray(r) * (m + 1) - np.asarray(q)) / m).tolist())
    return out, n_match


for n, k in enumerate(keys):
    img = cv2.imread(str(test_root/k), cv2.IMREAD_COLOR)
    colored = False
    if is_colored(img):
        colored = True; img = cv2.cvtColor(lut.to_gray(img), cv2.COLOR_GRAY2BGR)
    saved = [np.asarray(o['points'], np.float64) for o in doc['pred'][k]]
    inputs = saved
    if not colored:
        rq = np.asarray(doc['raw'][k]['quads'], np.float64).reshape(-1, 4, 2); rc = doc['raw'][k]['conf']
        q0 = [rq[i] for i in range(len(rq)) if rc[i] >= meta['conf']]
        q1 = [q0[i] for i in small_keep(q0, img.shape, meta['small_frac'])]
        sq, src_ = snap_quads(img, [q.astype(np.float32) for q in q1], use_contour=True)
        if meta['refine'] > 0 and sq:
            sq = refine_quads(img, sq, radius=meta['refine'])
        k2 = small_keep(sq, img.shape, meta['small_frac'])
        final = [np.asarray(sq[i], np.float64) for i in k2]; srcf = [src_[i] for i in k2]
        if len(final) != len(saved) or any(np.abs(a - b).max() > 1e-3 for a, b in zip(final, saved)):
            mism += 1; inputs = saved
        else:
            inputs = [q1[s] if s >= 0 else f for s, f in zip(srcf, final)]
    rec = {'colored': colored, 'inputs': [np.asarray(q).tolist() for q in inputs], 'det': {}, 'cnt': {}}
    if saved:
        orig_h, _ = hyb_snap(img, inputs); rec['orig_h'] = [np.asarray(q).tolist() for q in orig_h]
        pv = flipped_views(primary, img, meta['conf'])
        rec['det']['primary'], rec['cnt']['primary'] = per_det(inputs, pv)
        for name, sz, m in models:
            v = flipped_views(m, img, meta['conf'], include_orig=True, imgsz=sz)
            rec['det'][name], rec['cnt'][name] = per_det(inputs, v)
        n_obj += len(saved)
    else:
        rec['orig_h'] = []
    res[k] = rec
    if n % 50 == 0:
        print(json.dumps({'n': n, 'k': k, 'sec': round(time.time() - t0)}), flush=True)
(OUT_DIR/'IR_stage1.json').write_text(json.dumps(res), encoding='utf-8')
summary = {'images': len(keys), 'objects': n_obj, 'raw_reconstruction_mismatch_images': mism, 'detectors': ['primary'] + [m[0] for m in models],
           'primary_weights': meta['weights'], 'sec': round(time.time() - t0)}
(OUT_DIR/'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
print('GEO40 ' + json.dumps(summary), flush=True)
'''
prog = head + main
ast.parse(prog)
assert '<HOST_ACCOUNT>' not in prog
(J / 'geo_v40_stage1_run.py').write_text(prog, encoding='utf-8')
print('ok', len(prog))
