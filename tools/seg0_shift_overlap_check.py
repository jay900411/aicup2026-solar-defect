# 用法：經 stdin 串在 tools/seg0_tracks.py 後面送到 5090 執行（沿用它的 ROOT、load、det_ir、frames、centers、sides），唯讀、只用 CPU。
# 補完 11/10 沒做的確認（experiments.md「段 0 是不是同一場景」）：段 0 的影格是不是「錯開整數個模組」的重疊拍攝。
#   每對影格先用最近鄰平移＋仿射對位，再試整數個模組的位移 s = a·u + b·v（u、v＝陣列沿模組短邊、長邊的晶格向量），
#   比較兩張影格在對應模組上的「去趨勢亮度殘差」（每張影格扣掉二次曲面，去掉暗角與溫度梯度）的相關係數：
#   同一片模組 → 某個位移下很高，而且明顯高於其他位移；不同區塊 → 所有位移都接近 0。
#   同時看共同訓練三種子集成的熱點分數在最佳位移下是否一致（只用我們自己的模型分數，不用公開群或標註）。
# 只讀測試影像、我們自己的偵測框與模型分數，不讀任何標註；不寫檔。
import time
import cv2
sys.path.insert(0, str(ROOT/'code_releases'/'combo-b111890'/'src'))
from spkit.predict_obb import load_image_for_model  # noqa: E402
from spkit.data.ironbow import IronbowLUT  # noqa: E402

A_MAX = globals().get('A_MAX', 6); B_MAX = globals().get('B_MAX', 3)
lut = IronbowLUT.load(str(ROOT/'data/derived/ironbow_lut.json'))
test_root = ROOT/'data/test/9_30_test_set'
ens_raw = load(ROOT/'runs/research_20261112/scores_r9_ens3.json')
ens_by_name = {pathlib.Path(k).name: v for k, v in ens_raw.items()}
t0 = time.time()


def canon(e):
    return -e if (e[0] < 0 or (abs(e[0]) < 1e-9 and e[1] < 0)) else e


def frame_info(k):
    img = load_image_for_model(str(test_root/k), lut)
    g = (img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)).astype(np.float32)
    c = centers(k); vals, us, vs = [], [], []
    for o in det_ir[k]:
        p = np.asarray(o['points'], float); ci = p.mean(0); q = np.round(ci + 0.5 * (p - ci)).astype(np.int32)
        x0, y0 = np.maximum(q.min(0), 0); x1, y1 = q.max(0) + 1
        patch = g[y0:y1, x0:x1]
        if patch.size == 0:
            vals.append(np.nan); continue
        m = np.zeros(patch.shape, np.uint8); cv2.fillConvexPoly(m, q - (x0, y0), 1)
        vals.append(float(patch[m.astype(bool)].mean()) if m.any() else np.nan)
    for o, ci in zip(det_ir[k], c):
        p = np.asarray(o['points'], float); e1, e2 = p[1] - p[0], p[2] - p[1]
        if np.linalg.norm(e1) < np.linalg.norm(e2):
            e1, e2 = e2, e1
        L, S = np.linalg.norm(e1), np.linalg.norm(e2)
        if L < 1e-6 or S < 1e-6:
            continue
        el, es = canon(e1 / L), canon(e2 / S)
        d = c - ci; pl, ps = d @ el, d @ es
        ms = (np.abs(pl) < 0.3 * S) & (ps > 0.5 * S) & (ps < 2.0 * S)
        ml = (np.abs(ps) < 0.3 * S) & (pl > 0.5 * L) & (pl < 2.0 * L)
        if ms.any():
            us.append(d[np.argmin(np.where(ms, ps, np.inf))])
        if ml.any():
            vs.append(d[np.argmin(np.where(ml, pl, np.inf))])
    v = np.array(vals); ok = np.isfinite(v)
    x = (c[:, 0] - c[:, 0].mean()) / (c[:, 0].std() + 1e-9); y = (c[:, 1] - c[:, 1].mean()) / (c[:, 1].std() + 1e-9)
    X = np.c_[np.ones_like(x), x, y, x * x, x * y, y * y]
    beta, *_ = np.linalg.lstsq(X[ok], v[ok], rcond=None)
    e = ens_raw.get(k) or ens_by_name.get(pathlib.Path(k).name) or {}
    sc = np.array([e.get(str(i), np.nan) for i in range(len(c))], float)
    return {'c': c, 'resid': v - X @ beta, 'ens': sc, 'short': float(np.median(sides(k)[:, 1])), 'n': len(c),
            'u': np.median(np.array(us), 0) if len(us) >= 5 else None, 'v': np.median(np.array(vs), 0) if len(vs) >= 5 else None}


def affine_to(ref, oth):
    c_ref, c = ref['c'], oth['c']; short = ref['short']
    d = np.linalg.norm(c[:, None] - c_ref[None], axis=2)
    shift = np.median(c - c_ref[d.argmin(1)], axis=0)
    d = np.linalg.norm((c - shift)[:, None] - c_ref[None], axis=2)
    nn = d.argmin(1); ok = d[np.arange(len(c)), nn] < short
    if ok.sum() < 6:
        return None
    X = np.c_[c[ok], np.ones(ok.sum())]; A, *_ = np.linalg.lstsq(X, c_ref[nn[ok]], rcond=None)
    return np.c_[c, np.ones(len(c))] @ A


def match(c_ref, ca, tol):
    d = np.linalg.norm(ca[:, None] - c_ref[None], axis=2)
    nn = d.argmin(1); r = d[np.arange(len(ca)), nn]; back = d.argmin(0)
    j = np.nonzero((r < tol) & (back[nn] == np.arange(len(ca))))[0]
    return nn[j], j


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 12:
        return float('nan')
    a, b = a[ok], b[ok]
    if a.std() < 1e-9 or b.std() < 1e-9:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


info = {k: frame_info(k) for k in frames}
all_ens = np.concatenate([f['ens'][np.isfinite(f['ens'])] for f in info.values()])
T = float(np.percentile(all_ens, 92)) if len(all_ens) else float('nan')  # 約等於段 0 熱點的比例（約 8%）
t_load = time.time() - t0


def scan_pair(k1, k2):
    """回傳 (依亮度殘差相關由高到低排序的 [(r, a, b, n, r_ens, jac, n_flag)], k2 對位到 k1 的模組中心)；不能比時回傳 None。"""
    F1, F2 = info[k1], info[k2]
    if F1['u'] is None or F1['v'] is None:
        return None
    if not (0.85 <= F2['short'] / F1['short'] <= 1.18 and 0.7 <= F2['n'] / F1['n'] <= 1.43):
        return None
    ca = affine_to(F1, F2)
    if ca is None:
        return None
    res = []
    for a in range(-A_MAX, A_MAX + 1):
        for b in range(-B_MAX, B_MAX + 1):
            i1, i2 = match(F1['c'], ca + a * F1['u'] + b * F1['v'], 0.4 * F1['short'])
            if len(i1) < 12:
                continue
            r = corr(F1['resid'][i1], F2['resid'][i2])
            if not np.isfinite(r):
                continue
            h1, h2 = F1['ens'][i1] > T, F2['ens'][i2] > T
            jac = float((h1 & h2).sum() / max((h1 | h2).sum(), 1))
            res.append((r, a, b, len(i1), corr(F1['ens'][i1], F2['ens'][i2]), jac, int((h1 | h2).sum())))
    res.sort(key=lambda t: -t[0])
    return res, ca


rows_all = []
for a_i, k1 in enumerate(frames if globals().get('SHIFT_MAIN', True) else []):
    for k2 in frames[a_i + 1:]:
        out_pair = scan_pair(k1, k2)
        if out_pair is None or len(out_pair[0]) < 3:
            continue
        res = out_pair[0]
        r00 = next((t[0] for t in res if t[1] == 0 and t[2] == 0), float('nan'))
        rows_all.append({'k1': pathlib.Path(k1).stem, 'k2': pathlib.Path(k2).stem, 'same_n': F1['n'] == F2['n'],
                         'best': [round(res[0][0], 3), res[0][1], res[0][2], res[0][3], round(res[0][4], 3), round(res[0][5], 3), res[0][6]],
                         'second_r': round(res[1][0], 3), 'r00': round(r00, 3), 'median_r_other': round(float(np.median([t[0] for t in res[1:]])), 3),
                         'median_jac_other': round(float(np.median([t[5] for t in res[1:]])), 3)})
best_r =np.array([r['best'][0] for r in rows_all]); margin = np.array([r['best'][0] - r['second_r'] for r in rows_all])
strong = [r for r in rows_all if r['best'][0] >= 0.6 and r['best'][0] - r['second_r'] >= 0.25 and r['best'][3] >= 20]
shift_hist = {}
for r in strong:
    key = f"{r['best'][1]},{r['best'][2]}"; shift_hist[key] = shift_hist.get(key, 0) + 1
out = {'frames': len(frames), 'pairs_tested': len(rows_all), 'sec_load': round(t_load), 'sec_total': round(time.time() - t0), 'ens_flag_threshold_logit': round(T, 3),
       'frames_without_lattice': sum(1 for f in info.values() if f['u'] is None or f['v'] is None),
       'best_r_median_p90_max': [round(float(np.median(best_r)), 3), round(float(np.percentile(best_r, 90)), 3), round(float(best_r.max()), 3)] if len(best_r) else None,
       'margin_median_p90': [round(float(np.median(margin)), 3), round(float(np.percentile(margin, 90)), 3)] if len(margin) else None,
       'r_other_shifts_median': round(float(np.median([r['median_r_other'] for r in rows_all])), 3) if rows_all else None,
       'r00_median_same_n': round(float(np.nanmedian([r['r00'] for r in rows_all if r['same_n']])), 3) if rows_all else None,
       'strong_pairs': len(strong), 'strong_same_n': sum(r['same_n'] for r in strong),
       'strong_shift_hist_top': sorted(shift_hist.items(), key=lambda kv: -kv[1])[:12],
       'strong_flag_jaccard_best_vs_other_median': [round(float(np.median([r['best'][5] for r in strong])), 3), round(float(np.median([r['median_jac_other'] for r in strong])), 3)] if strong else None,
       'strong_ens_corr_best_median': round(float(np.nanmedian([r['best'][4] for r in strong])), 3) if strong else None,
       'frames_in_strong_pairs': len({r['k1'] for r in strong} | {r['k2'] for r in strong}),
       'top_pairs': sorted(rows_all, key=lambda r: -r['best'][0])[:12]}
if globals().get('SHIFT_MAIN', True):  # SHIFT_MAIN = False 時只載入函式與 info，給後面串接的工具用
    print('SHIFT_OVERLAP', json.dumps(out, ensure_ascii=False))
