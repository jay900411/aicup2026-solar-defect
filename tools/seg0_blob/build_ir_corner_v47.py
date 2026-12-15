# 本機（12/02，#204）：紅外偽彩色角點回歸的部署版——產生遠端程式 ir_corner_v47_remote.py。
#   試點（11/25 03:15，tmp/v20/ir_corner_pilot_remote.py，SIM＝True）：留一航次「內部角點打五折」G08 +0.0069、G09 +0.0048、G12 +0.0022、G04 +0.0002；
#   換算總分約 +0.0004～+0.0008；限制：只套偽彩色 IR（段 0），而且 v26 曾在偽彩色上出錯。
#   部署：用試點同一套取樣（四個航次、各自用沒看過該航次的折偵測器當基準框、模擬偽彩色）訓練一個回歸器（全部四航次），
#   套到 v39a 段 0 的 IR 框（v38c 的偏差校正雙偵測器平均），只動「內部角點」、修正量打五折、面積比 0.75～1.3 之外不改。
#   限制（先寫）：回歸器是對試點的基準框學的，v39a 段 0 框是另一套做法；靠下面的黑區關卡把關。
# 關卡（12/02 寫定，看結果前）：box_gate2（段 0 IR、遮罩放大 8 倍、次像素填框）上，候選的「蓋到黑區比例」與「非黑區沒蓋到比例」都不能比 v39a 差；
#   過了才組檔登記；沒過就照實記、不傳。
# 用法：python build_ir_corner_v47.py（產生遠端程式）；跑完存 $J/ir_corner_v47_out.json 後 python build_ir_corner_v47.py --build。
import json
import os
import pathlib
import sys

W = pathlib.Path(__file__).resolve().parents[2]
T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'
UP = pathlib.Path.home() / 'Downloads/aicup_upload'
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
seg0 = {stem(f) for s in segs if s['seg'] == 0 for f in s['frames']}
v39 = json.loads((UP / 'v39a_v35d_plus_v38c_seg0boxes/submission.json').read_bytes().decode('utf-8'))
S0 = {k: [o['points'] for o in v] for k, v in v39.items() if '/IR/' in k and stem(k) in seg0}
if len(sys.argv) < 2 or sys.argv[1] != '--build':
    pilot = (T / 'v20/ir_corner_pilot_remote.py').read_text(encoding='utf-8')
    head = pilot[:pilot.index("SIM = bool(globals().get('SIM', False))")]
    net_def = pilot[pilot.index('class Net(nn.Module):'):pilot.index('def apply(rec, pred, mode):')]
    body = head + '''SIM = True
recs = {}
t0 = time.time()
for mod, prim, sec, grps, sim in RUNS:
    if sim != SIM:
        continue
    have = set(frame_ids(str(train_root), mod))
    for g in grps:
        frames = sorted(f for f, gg in groups.items() if gg == g and f in have)[:MAX_FRAMES]
        gt_raw = load_train_gt(str(train_root), frames=frames, modalities=(mod,))
        R = []
        for k, objs_gt in gt_raw.items():
            img = load_image_for_model(str(train_root/mod/'image'/pathlib.Path(k).name), lut, sim)
            objs = base_objects(views(prim, img, 1280)[0], img)
            base = [np.asarray(q, np.float64) for q in snap(img, objs, mod)]; kinds = kinds_of(img, objs, mod)
            gts = [{'label': SP, 'points': o['points']} for o in objs_gt]
            P0 = [{'label': SP, 'points': q.tolist()} for q in base]
            m = {pi: gi for gi, pi, iou in match_image(gts, P0, SP)}
            mask = (img.max(axis=2) < 8).astype(np.uint8) if img.ndim == 3 else (img < 8).astype(np.uint8)
            samples = []
            for i, q in enumerate(base):
                kd = kinds[i] if i < len(kinds) else ''
                gq = np.asarray(gts[m[i]]['points'], np.float64) if i in m else None
                for j in range(4):
                    inner = len(kd) == 4 and (kd[(j - 1) % 4] != 'o' or kd[j] != 'o')
                    x, (c, u, n) = crop(img, mask, q, j)
                    tgt = None
                    if gq is not None and gq.shape == (4, 2):
                        ga = align_corners(q, gq); d = ga[j] - c
                        tgt = np.clip([float(np.dot(d, u)), float(np.dot(d, n))], -CLIP, CLIP)
                    samples.append((i, j, inner, x, tgt))
            R.append({'k': k, 'gt': gts, 'base': base, 'kinds': kinds, 'samples': samples})
        recs[g] = R
        print(json.dumps({'done': g, 'frames': len(R), 'sec': round(time.time() - t0)}), flush=True)


''' + net_def + '''
net, n_tr, mae_tr = train(['G08', 'G09', 'G12', 'G04'])
print(json.dumps({'trained': n_tr, 'target_mae': round(mae_tr, 3)}), flush=True)
TEST = ROOT / 'data/test/9_30_test_set'
S0 = json.loads(r"""__S0__""")
out = {}; stat = {'boxes': 0, 'inner_corners': 0, 'moved_boxes': 0, 'area_guard': 0, 'shift_px': []}
for k, qs in S0.items():
    img = load_image_for_model(str(TEST / k), lut, False)
    base = [np.asarray(q, np.float64) for q in qs]
    kinds = kinds_of(img, base, 'IR')
    mask = (img.max(axis=2) < 8).astype(np.uint8) if img.ndim == 3 else (img < 8).astype(np.uint8)
    samples = []
    for i, q in enumerate(base):
        kd = kinds[i] if i < len(kinds) else ''
        for j in range(4):
            inner = len(kd) == 4 and (kd[(j - 1) % 4] != 'o' or kd[j] != 'o')
            if inner:
                x, _ = crop(img, mask, q, j); samples.append((i, j, x))
    newq = [q.copy() for q in base]
    if samples:
        X = torch.from_numpy(np.stack([s[2] for s in samples]))
        with torch.no_grad():
            pred = np.concatenate([net(X[b:b + 512].to(dev)).cpu().numpy() for b in range(0, len(X), 512)])
        for (i, j, _), d in zip(samples, pred):
            c, u, n = canon(base[i], j)
            newq[i][j] = c + 0.5 * (d[0] * u + d[1] * n)
            stat['shift_px'].append(float(0.5 * np.hypot(*d)))
    res = []
    for q0, q1 in zip(base, newq):
        a0 = abs(cv2.contourArea(q0.astype(np.float32))); a1 = abs(cv2.contourArea(q1.astype(np.float32)))
        ok = a0 > 0 and 0.75 <= a1 / a0 <= 1.3
        stat['area_guard'] += int(not ok); stat['moved_boxes'] += int(ok and not np.allclose(q0, q1))
        res.append((q1 if ok else q0).tolist())
    stat['boxes'] += len(base); stat['inner_corners'] += len(samples)
    out[k] = res
sp = np.array(stat['shift_px']) if stat['shift_px'] else np.zeros(1)
stat['shift_px'] = {'median': round(float(np.median(sp)), 3), 'p90': round(float(np.percentile(sp, 90)), 3), 'max': round(float(sp.max()), 3)}
print('STAT ' + json.dumps(stat), flush=True)
print('OUT ' + json.dumps(out), flush=True)
'''
    body = body.replace('__S0__', json.dumps(S0))
    import ast
    ast.parse(body)
    p = J / 'ir_corner_v47_remote.py'
    p.write_text(body, encoding='utf-8'); print(p, '段 0 IR 影像', len(S0), '框', sum(len(v) for v in S0.values()))
    sys.exit(0)
# ---------- --build ----------
sys.path.insert(0, str(W / 'tools/final_chain'))
from chain_guard import load, save  # noqa: E402
import subprocess  # noqa: E402
NEW = json.loads((J / 'ir_corner_v47_out.json').read_text())
base = load(UP / 'v39a_v35d_plus_v38c_seg0boxes/submission.json', '175588b7494a20e66cf10364f2b77a5b')
new = {k: [dict(o) for o in v] for k, v in base.items()}
nmod = 0
for k, qs in NEW.items():
    assert len(qs) == len(base[k])
    for j, q in enumerate(qs):
        if q != base[k][j]['points']:
            new[k][j]['points'] = q; nmod += 1
assert all(len(new[k]) == len(base[k]) and all(a['label'] == b['label'] for a, b in zip(new[k], base[k])) for k in base)
name = 'v47a_v39a_seg0_ircorner'
d = UP / name; d.mkdir(exist_ok=True)
h = save(d / 'submission.json', json.dumps(new, ensure_ascii=False, separators=(',', ':')).encode('utf-8'), None)
kit = T / 'kit'
r = subprocess.run([sys.executable, '-I', str(kit / 'make_submission.py'), '--check', str(d / 'submission.json'), '--test-images', str(kit / 'test_images.csv')], capture_output=True, text=True)
print(name, '改了', nmod, '個框｜MD5', h, '｜', (r.stdout.strip().splitlines() or [r.stderr[-200:]])[0])
