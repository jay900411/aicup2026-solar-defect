# 本機（12/02，#204）：產生遠端程式 ir_corner_v38val_remote.py——把角點回歸器放到「和現在最終檔同一套做法」的基準框上驗（v26 教訓）。
#   v39a 段 0 的 IR 框＝v38c：v26 的 ens2flip（主偵測器 3 個翻轉＋第二偵測器 4 個方向，1280，對齊平均）→ hyb 邊緣貼合 → 每條邊往內收約 0.1 px
#   （段 0 內部邊 0.097、外緣邊 0.098；build_v38_boxes.py）。
#   留一航次（G08、G09、G12、G04，模擬偽彩色）：
#     (i) 回歸器照 v47a 的做法（在試點的單偵測器基準框上學），套到 v38c 式基準框 → 驗 v47a 本身；
#     (ii) 回歸器改在 v38c 式基準框上學，套到 v38c 式基準框 → 強版本。
#   兩者都只動內部角點、修正打五折、面積比 0.75～1.3；報 F1 差與框面積比。
# 判讀（12/02 寫定，看結果前）：(i) 四個留出航次的 F1 差都 ≥0、而且密集三航次平均 ≥ +0.001 → v47a 可以當上傳候選；
#   (i) 不過但 (ii) 過 → 用 (ii) 重做部署版、再跑一次黑區關卡；兩者都不過 → #204 結案，不傳。
import os
import pathlib

T = pathlib.Path(os.environ['AICUP_WORK'])
J = T / 'v20/hn_r1'
pilot = (T / 'v20/ir_corner_pilot_remote.py').read_text(encoding='utf-8')
head = pilot[:pilot.index("SIM = bool(globals().get('SIM', False))")]
net_def = pilot[pilot.index('class Net(nn.Module):'):pilot.index('def apply(rec, pred, mode):')]
body = head + r'''
SIM = True
DELTA = 0.0975


def shrink_q(q, d):
    """每條邊往內收 d（沿內法線平移後求相鄰兩線交點）；失敗就回原框。"""
    c = q.mean(0); lines = []
    for j in range(4):
        a, b = q[j], q[(j + 1) % 4]; u = b - a; L = float(np.hypot(*u))
        if L < 1e-6:
            return q
        u = u / L; n = np.array([u[1], -u[0]])
        if np.dot((a + b) / 2 - c, n) > 0:
            n = -n   # n 指向框內
        lines.append((a + d * n, u))
    out = []
    for j in range(4):
        (p1, u1), (p2, u2) = lines[(j - 1) % 4], lines[j]
        x = intersect(p1, u1, p2, u2)
        if x is None or not np.all(np.isfinite(x)):
            return q
        out.append(x)
    return np.array(out)


def samples_for(img, mask, base, kinds, gts):
    P0 = [{'label': SP, 'points': q.tolist()} for q in base]
    m = {pi: gi for gi, pi, iou in match_image(gts, P0, SP)}
    S_ = []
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
            S_.append((i, j, inner, x, tgt))
    return S_


recs = {}; recs38 = {}
t0 = time.time()
for mod, prim, sec, grps, sim in RUNS:
    if sim != SIM:
        continue
    have = set(frame_ids(str(train_root), mod))
    for g in grps:
        frames = sorted(f for f, gg in groups.items() if gg == g and f in have)[:MAX_FRAMES]
        gt_raw = load_train_gt(str(train_root), frames=frames, modalities=(mod,))
        R = []; R38 = []
        for k, objs_gt in gt_raw.items():
            img = load_image_for_model(str(train_root/mod/'image'/pathlib.Path(k).name), lut, sim)
            vp = views(prim, img, 1280); vs = views(sec, img, 1280)
            objs = base_objects(vp[0], img)
            mask = (img.max(axis=2) < 8).astype(np.uint8) if img.ndim == 3 else (img < 8).astype(np.uint8)
            gts = [{'label': SP, 'points': o['points']} for o in objs_gt]
            base = [np.asarray(q, np.float64) for q in snap(img, objs, mod)]; kinds = kinds_of(img, objs, mod)
            R.append({'k': k, 'gt': gts, 'base': base, 'kinds': kinds, 'samples': samples_for(img, mask, base, kinds, gts)})
            ens = refine(objs, vp[1:] + vs)
            b38 = [shrink_q(np.asarray(q, np.float64), DELTA) for q in snap(img, ens, mod)]
            k38 = kinds_of(img, b38, mod)
            R38.append({'k': k, 'gt': gts, 'base': b38, 'kinds': k38, 'samples': samples_for(img, mask, b38, k38, gts)})
        recs[g] = R; recs38[g] = R38
        print(json.dumps({'done': g, 'frames': len(R), 'sec': round(time.time() - t0)}), flush=True)


''' + net_def + r'''
def apply_half(rec, pred):
    qs = [q.copy() for q in rec['base']]
    for (i, j, inner, x, tgt), d in zip(rec['samples'], pred):
        if not inner:
            continue
        c, u, n = canon(rec['base'][i], j)
        qs[i][j] = c + 0.5 * (d[0] * u + d[1] * n)
    out = []
    for q0, q1 in zip(rec['base'], qs):
        a0 = abs(cv2.contourArea(q0.astype(np.float32))); a1 = abs(cv2.contourArea(q1.astype(np.float32)))
        out.append(q1 if a0 > 0 and 0.75 <= a1 / a0 <= 1.3 else q0)
    return out


ALL = ['G08', 'G09', 'G12', 'G04']
res = {}
for h in ALL:
    tr = [g for g in ALL if g != h]
    for tag, R_train in (('i_train_on_plain', recs), ('ii_train_on_v38', recs38)):
        global recs_backup
        X = np.stack([s[3] for g in tr for r in R_train[g] for s in r['samples'] if s[4] is not None])
        Y = np.stack([s[4] for g in tr for r in R_train[g] for s in r['samples'] if s[4] is not None]).astype(np.float32)
        net = Net(X.shape[1]).to(dev); opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        Xt = torch.from_numpy(X); Yt = torch.from_numpy(Y)
        for ep in range(10):
            perm = torch.randperm(len(Xt))
            for b in range(0, len(Xt), 256):
                idx_ = perm[b:b + 256]
                loss = nn.functional.smooth_l1_loss(net(Xt[idx_].to(dev)), Yt[idx_].to(dev))
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        G_ = {}; Pb = {}; Pc = {}; ab = 0.0; ac = 0.0
        for r in recs38[h]:
            G_[r['k']] = r['gt']; pred = predict(net, r['samples']); qc = apply_half(r, pred)
            Pb[r['k']] = [{'label': SP, 'points': q.tolist()} for q in r['base']]
            Pc[r['k']] = [{'label': SP, 'points': np.asarray(q).tolist()} for q in qc]
            ab += sum(abs(cv2.contourArea(q.astype(np.float32))) for q in r['base']); ac += sum(abs(cv2.contourArea(np.asarray(q, np.float32))) for q in qc)
        fb = evaluate(G_, Pb, keys=list(G_)).per_class[SP]['F1']; fc = evaluate(G_, Pc, keys=list(G_)).per_class[SP]['F1']
        res.setdefault(h, {})[tag] = {'f1_v38base': round(fb, 5), 'delta_inner_half': round(fc - fb, 5), 'area_ratio': round(ac / max(ab, 1), 5)}
        print(json.dumps({'heldout': h, 'arm': tag, **res[h][tag]}), flush=True)
print('RES ' + json.dumps(res), flush=True)
'''
import ast  # noqa: E402
ast.parse(body)
out = J / 'ir_corner_v38val_remote.py'
out.write_text(body, encoding='utf-8'); print(out)
