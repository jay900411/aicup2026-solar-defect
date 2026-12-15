# 用法：前面加一行 `SHIFT_MAIN = False`，再依序串 tools/seg0_tracks.py、tools/seg0_shift_overlap_check.py、本檔，
#   經 stdin 送到 5090 執行（唯讀測試影像、只用 CPU）。可加 N_MIN、TOPC、R_KEEP、OUT。
# 段 0 重拍同一場景（11/13 發現）：
#   第一版只用「每片模組的平均亮度」比對，陣列的週期結構讓錯的位移也有 0.9 以上的相關，union-find 串出 253 次觀測的假群集。
#   第二版改用模組內部 5×9 的亮度圖樣（扣掉每片平均、再扣掉整張影格的共同圖樣，只留這一片自己的電池片溫度細節）：
#   每對影格取平均亮度相關最高的前 TOPC 個位移（對到 ≥ N_MIN 片），各算內部圖樣相關 r_desc，取最高者；
#   另取平均亮度排名第 TOPC+3 的位移算 r_desc，當「假對位」的對照分布。
# 輸出（另存 OUT，不覆寫）：r_desc 分布、r_desc ≥ R_KEEP 的影格對與對到的模組、段 0 各量測群的成員、三種子集成分數。
#   門檻在本機依分布決定，群集、衝突檢查與 B 的一致性也在本機算。
# 只讀測試影像、我們自己的偵測框與模型分數、帶層級的量測群成員；不讀任何標註或逐個公開分數。
from spkit.ir_band_selection import anchor_threshold, select_band, select_vlm_band  # noqa: E402

N_MIN = globals().get('N_MIN', 20); TOPC = globals().get('TOPC', 4); R_KEEP = globals().get('R_KEEP', 0.3); NX, NY = 5, 9
OUT = globals().get('OUT', 'runs/research_20261113/seg0_dup_pairs_v2.json')
stem = lambda k: pathlib.Path(k).stem


def descriptors(k):
    img = load_image_for_model(str(test_root/k), lut)
    g = (img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)).astype(np.float32)
    F = info[k]; c = F['c']; u, v = F['u'], F['v']
    gx, gy = np.meshgrid(np.linspace(-0.8, 0.8, NX), np.linspace(-0.8, 0.8, NY))
    pts = c[:, None, None, :] + (gx[..., None] * (u / 2) + gy[..., None] * (v / 2))[None]
    mx = np.ascontiguousarray(pts[..., 0].reshape(len(c), -1), np.float32)
    my = np.ascontiguousarray(pts[..., 1].reshape(len(c), -1), np.float32)
    H, W = g.shape
    valid = ((mx >= 0) & (mx <= W - 1) & (my >= 0) & (my <= H - 1)).all(1)
    s = cv2.remap(g, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    d = s - s.mean(1, keepdims=True)
    if valid.sum() >= 5:
        d = d - d[valid].mean(0, keepdims=True)
    d = d / (d.std(1, keepdims=True) + 1e-6)
    d[~valid] = np.nan
    return d.reshape(len(c), NY, NX)


def affine_A(ref, oth):  # 和 affine_to 相同的計算，只是回傳仿射矩陣本身（3×2）
    c_ref, c = ref['c'], oth['c']; short = ref['short']
    d = np.linalg.norm(c[:, None] - c_ref[None], axis=2)
    shift = np.median(c - c_ref[d.argmin(1)], axis=0)
    d = np.linalg.norm((c - shift)[:, None] - c_ref[None], axis=2)
    nn = d.argmin(1); ok = d[np.arange(len(c)), nn] < short
    if ok.sum() < 6:
        return None
    X = np.c_[c[ok], np.ones(ok.sum())]; A, *_ = np.linalg.lstsq(X, c_ref[nn[ok]], rcond=None)
    return A


def desc_r(k1, k2, i1, i2, A):
    D1 = desc[k1][i1]; D2 = desc[k2][i2]
    L = A[:2]
    if (info[k2]['u'] @ L) @ info[k1]['u'] < 0:
        D2 = D2[:, :, ::-1]
    if (info[k2]['v'] @ L) @ info[k1]['v'] < 0:
        D2 = D2[:, ::-1, :]
    ok = np.isfinite(D1).all((1, 2)) & np.isfinite(D2).all((1, 2))
    if ok.sum() < 8:
        return float('nan'), int(ok.sum())
    return float(np.corrcoef(D1[ok].ravel(), D2[ok].ravel())[0, 1]), int(ok.sum())


desc = {k: descriptors(k) for k in frames}
pairs_out, best_vals, null_vals = [], [], []
for a_i, k1 in enumerate(frames):
    for k2 in frames[a_i + 1:]:
        sp = scan_pair(k1, k2)
        if sp is None:
            continue
        res, ca = sp
        big = [t for t in res if t[3] >= N_MIN]
        if not big:
            continue
        A = affine_A(info[k1], info[k2]); F1 = info[k1]
        if A is None:
            continue
        cands = []
        for t in big[:TOPC]:
            i1, i2 = match(F1['c'], ca + t[1] * F1['u'] + t[2] * F1['v'], 0.4 * F1['short'])
            r, n_ok = desc_r(k1, k2, i1, i2, A)
            cands.append((r if np.isfinite(r) else -1.0, t, i1, i2, n_ok))
        cands.sort(key=lambda z: -z[0])
        rb, tb, i1b, i2b, nok = cands[0]
        best_vals.append(rb)
        if len(big) > TOPC + 2:
            t = big[TOPC + 2]
            i1, i2 = match(F1['c'], ca + t[1] * F1['u'] + t[2] * F1['v'], 0.4 * F1['short'])
            rn, _ = desc_r(k1, k2, i1, i2, A)
            if np.isfinite(rn):
                null_vals.append(rn)
        if rb >= R_KEEP:
            pairs_out.append({'k1': stem(k1), 'k2': stem(k2), 'r_desc': round(rb, 4), 'r_mean': round(tb[0], 4), 'a': tb[1], 'b': tb[2],
                              'n': int(len(i1b)), 'n_ok': nok, 'second_r_desc': round(cands[1][0], 4) if len(cands) > 1 else None,
                              'same_n': info[k1]['n'] == info[k2]['n'], 'i1': [int(x) for x in i1b], 'i2': [int(x) for x in i2b]})

# 段 0 各量測群（定義與 tools/seg0_score_eval.py 相同）＋今天上傳的兩段（還沒量）＋重建的 B
det_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det = det_doc['pred']
colored = {k: v['colored'] for k, v in det_doc['raw'].items()}
cls_d = load(ROOT/'runs/submit/v5c/cls_ir.json'); rel_doc = load(ROOT/'runs/submit/v3/relhot_ir.json')
vlm = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']
v5c = load(ROOT/'runs/submit/v5c/submission.json')
chosen = lambda p: {(k, int(x['obj'])) for k, rows in p.items() for x in rows if x['p_det'] == 1.0}
t_anchor = anchor_threshold(det, cls_d, colored, vlm, quantile=0.2)
top = {cap: chosen(select_vlm_band(det, cls_d, rel_doc, colored, vlm, threshold=t_anchor, cnn_high=0.001, rel_max=0.5, cap=cap, min_size=100)[0])
       for cap in (400, 800, 1200)}
low = chosen(select_band(det, cls_d, rel_doc, colored, cnn_low=0.01, cnn_high=0.05)) | \
    chosen(select_band(det, cls_d, rel_doc, colored, cnn_low=0.001, cnn_high=0.01))
dis = {(k, i) for k, i in low if vlm[k][i] < t_anchor}
vlm2, band3, v9d = top[800] - top[400], top[1200] - top[800], top[400]
v9c = chosen(select_band(det, cls_d, rel_doc, colored, cnn_low=0.0, cnn_high=0.001, rel_min=0.5))
st129 = {(k, int(i)) for k, i in load(ROOT/'runs/selftrain_seg0_r2/file3_candidates.json')['positions']} - dis - vlm2 - band3
nb = load(ROOT/'runs/selftrain_seg0_r2/next_batch.json')
rem321 = {(k, int(i)) for k, i in nb['remove']}; add100 = {(k, int(i)) for k, i in nb['add']}
rm216, rm105 = rem321 & v9d, rem321 - v9d
c210 = {(k, int(i)) for k, i in load(ROOT/'runs/featmodel_seg0_r1/c_batch_final.json')['add']}
c05 = {(k, i) for k in det for i, o in enumerate(v5c[k]) if o['label'] == 'hotspot' and colored[k]}
agree = low - dis
v10_hot = {(k, i) for k in det for i, o in enumerate(v10[k]) if o['label'] == 'hotspot'}
H_B = ((v10_hot - dis) | st129 | add100) - rem321
r9b100 = {(k, int(i)) for k, i in load(ROOT/'runs/research_20261112/r9_band100.json')['add']}
r9b200 = {(k, int(i)) for k, i in load(ROOT/'runs/research_20261112/r9_band200.json')['add']}
seg0set = set(frames)
named = {'c05': c05, 'agree': agree, 'dis': dis, 'vlm2': vlm2, 'band3': band3, 'v9c': v9c, 'v9d': v9d, 'st129': st129, 'rm105': rm105,
         'rm216': rm216, 'add100': add100, 'c210': c210, 'H_B': H_B, 'r9b100': r9b100, 'r9b200': r9b200}
bands = {name: sorted([stem(k), int(i)] for k, i in s if k in seg0set) for name, s in named.items()}
ens_out = {stem(k): [None if not np.isfinite(x) else round(float(x), 4) for x in info[k]['ens']] for k in frames}
bins = [-1.01, 0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
hist = lambda vals: {f'{lo:.1f}..{hi:.1f}': int(((np.array(vals) >= lo) & (np.array(vals) < hi)).sum()) for lo, hi in zip(bins[:-1], bins[1:])}
doc = {'N_MIN': N_MIN, 'TOPC': TOPC, 'R_KEEP': R_KEEP, 'n_modules': {stem(k): info[k]['n'] for k in frames},
       'r_desc_best_hist': hist(best_vals), 'r_desc_null_hist': hist(null_vals), 'pairs': pairs_out, 'bands': bands, 'ens3_logit': ens_out}
outp = ROOT/OUT
outp.parent.mkdir(parents=True, exist_ok=True)
if not outp.exists():
    outp.write_text(json.dumps(doc), encoding='utf-8')
print('DUP_V2', json.dumps({'pairs_scored': len(best_vals), 'null_scored': len(null_vals), 'r_desc_best_hist': doc['r_desc_best_hist'],
                            'r_desc_null_hist': doc['r_desc_null_hist'], 'pairs_kept': len(pairs_out),
                            'band_sizes_seg0': {k: len(v) for k, v in bands.items()}, 'written': str(outp.relative_to(ROOT)) if outp.exists() else None,
                            'sec': round(time.time() - t0)}, ensure_ascii=False))
