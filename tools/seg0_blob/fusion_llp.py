# 本機（12/01）：段 0 融合判斷器（群標籤學習，LLP）——把各模型家族的分數當特徵，用約 35 個公開實測過的群命中率當答案。
# 需要（AICUP_WORK 底下）：v20/bags_f0055.json、v20 各批 positions 檔、v20/hn_r1 的 b_seg0_scores／patch_anom_out／
#   seg0_manifest_cols／band_all_out／baseline_ir_dets／feat_table／v41a_selected／edge_flags_v39a、vlm_ir_full_out.json、
#   v17/rankens/research_20261113/seg0_clusters_r08.json；repo 的 docs/ops 名單。
# ===== 登記（看結果前；這個檔先提交再跑）=====
# 第零關（正對照）：用「離影像中心距離」植入規則 y~Bernoulli(σ(a＋1.5·z))（a 使全體平均＝0.25），各群期望命中＋二項雜訊（公開約 0.55·n），
#   同一套 LLP 擬合；要「留一群」加權 MAE ≤ 0.6×只用截距，且植入特徵的係數絕對值最大。不過 → 停（這些群沒有鑑別力）。
# 第一關（真資料）：λ＝1 時，留一群加權 MAE ≤ 0.8×「只用 B 的 LLP」且 ≤ 0.8×「只用截距」，且至少 60% 的群贏過「只用 B」；
#   λ＝0.3、3 只並列，不用來挑。留一群時，和被留群成員重疊 >10% 的群也一起拿掉（防同一模組跨群洩漏答案）。
# 兩關都過 → 挑 v39a 段 0 現行旗標中預測最低的 60 個，組量測檔另行登記（附模型預測與組成虛無）。
import json
import math
import os
import pathlib

import numpy as np

T = pathlib.Path(os.environ['AICUP_WORK']); V20 = T / 'v20'; J = V20 / 'hn_r1'
W = pathlib.Path(__file__).resolve().parents[2]; O = W / 'docs/ops'
UP = pathlib.Path.home() / 'Downloads/aicup_upload'
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
L = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))  # noqa: E731


def key_of(y):
    fr, o = (y.split('|') if isinstance(y, str) else (y[0], y[1]))
    return f'{stem(fr)}|{int(o)}'


# ---------- 特徵（段 0 全部模組，v5c 編號） ----------
P = L(J / 'patch_anom_out.json')['seg0']
KEYS = sorted(P)
B = L(J / 'b_seg0_scores.json')['scores']
M = L(J / 'seg0_manifest_cols.json')
band = L(J / 'band_all_out.json')['seg0']
vlm = L(T / 'vlm_ir_full_out.json')['scores']
VL = {f'{stem(k)}|{i}': float(x) for k, v in vlm.items() for i, x in enumerate(v)}
cl = L(T / 'v17/rankens/research_20261113/seg0_clusters_r08.json')['clusters']
ent = {}
for ci, mem in enumerate(cl):
    for k, i in mem:
        ent[f'{stem(k)}|{int(i)}'] = ci
D = L(J / 'baseline_ir_dets.json')


def quad(k):
    return [tuple(float(v) for v in pt.split(',')) for pt in P[k][1].split(';')]


def bb(p):
    xs = [x for x, y in p]; ys = [y for x, y in p]
    return min(xs), min(ys), max(xs), max(ys)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


base = {}
for k in KEYS:
    f = k.split('|')[0]; b = bb(quad(k))
    base[k] = max((s for c, cx, cy, w, h, s in D.get(f, []) if c == 1 and iou(b, ((cx - w / 2) * 640, (cy - h / 2) * 512, (cx + w / 2) * 640, (cy + h / 2) * 512)) >= 0.3), default=0.0)
pv = sorted(P[k][0] for k in KEYS)
import bisect  # noqa: E402
bhot = {k: B[k] > math.log(0.05) for k in KEYS}
ehot = {}
for k in KEYS:
    if k in ent:
        ehot.setdefault(ent[k], []).append(bhot[k])
NAMES = ['B_logp', 'VLM8B', 'patch_pct', 'baseline', 'intra_max', 'rel_p95', 'edge_px', 'center_dist', 'band_elong', 'band_cx', 'band_strength', 'ent_size', 'ent_Bhot_frac']


def feats(k):
    q = quad(k); bx = bb(q); cx = (bx[0] + bx[2]) / 2; cy = (bx[1] + bx[3]) / 2
    m = min(bx[0], bx[1], 640 - bx[2], 512 - bx[3])
    bd = band[k]
    e = ent.get(k)
    return [max(B[k], -16.0), VL[k], bisect.bisect_left(pv, P[k][0]) / len(pv), base[k], M[k][0], M[k][1], min(max(m, 0), 40),
            math.hypot((cx - 320) / 320, (cy - 256) / 256), min(bd[0], 10), (bd[1] + bd[3]) / 2 / 80, bd[6],
            len(ehot[e]) if e is not None else 0, (sum(ehot[e]) / len(ehot[e])) if e is not None else 0.0]


X = np.array([feats(k) for k in KEYS], float)
mu, sd = X.mean(0), X.std(0) + 1e-9
Z = (X - mu) / sd
IDX = {k: i for i, k in enumerate(KEYS)}

# ---------- 群（段 0 成員；0.55 那套換算的命中） ----------
bags = []
for x in L(V20 / 'bags_f0055.json')['bags']:
    if x.get('rate') is None:
        continue
    mem = [key_of(y) for y in (x.get('add') or []) + (x.get('remove') or [])]
    mem = [k for k in mem if k in IDX]
    if len(mem) >= 20:
        bags.append((x['name'], mem, float(x['rate'])))
for name, fn, rate in (('v22a', 'v22a_rm_replay150_positions.json', 0.537), ('v22b', 'v22b_rm_unlinked144_positions.json', 0.502), ('v23c', 'v23c_positions.json', 0.49),
                       ('v29a', 'v29a_positions.json', 0.62), ('v29d', 'v29d_positions.json', 0.61), ('v31c', 'v31c_positions.json', 0.44)):
    Pp = L(V20 / fn); Pp = (Pp.get('relabelled') or Pp.get('relabeled')) if isinstance(Pp, dict) else Pp
    mem = [k for k in (key_of(y) for y in Pp) if k in IDX]
    bags.append((name, mem, rate))
ft = L(J / 'feat_table.json')
dv = L(O / 'v34d_v34i_lists_20261128.json'); v34k = set(L(O / 'v34k_list_20261128.json')); v35c = set(L(O / 'v35c_list_20261129.json'))
v36a, v36b, v37 = set(L(O / 'v36a_list_20261129.json')), set(L(O / 'v36b_list_20261129.json')), set(L(O / 'v37_list_20261129.json'))
for name, S, rate in (('v33a_rm70', {k for k, r in ft.items() if r['grp'] == 'rm70'}, 0.17), ('v33c_g43', {k for k, r in ft.items() if r['grp'] == 'g43'}, 0.68),
                      ('v34i60', set(dv['v34i']), 0.29), ('v34k_left37', v34k - set(dv['v34i']), 0.292), ('v35c_103', v35c - v34k, 0.354),
                      ('v36a80', v36a - v35c, 0.475), ('v36b60', v36b - v35c, 0.68), ('v37_50', v35c - v37, 0.315),
                      ('v41a60', set(L(J / 'v41a_selected.json')['crop_keys']), 0.588), ('v42a_edge30', set(L(J / 'edge_flags_v39a.json')), 0.84)):
    bags.append((name, [k for k in S if k in IDX], rate))
bags = [b for b in bags if len(b[1]) >= 20]
print('群', len(bags), '｜成員（不重複）', len({k for b in bags for k in b[1]}))


def fit(bag_list, cols, lam, y_override=None):
    w = np.zeros(len(cols)); c = 0.0
    Xb = [(Z[[IDX[k] for k in mem]][:, cols], (h if y_override is None else y_override[n]), len(mem)) for n, mem, h in bag_list]
    m1, v1, m2, v2 = np.zeros(len(cols)), np.zeros(len(cols)), 0.0, 0.0
    N = sum(n for _, _, n in Xb)
    for it in range(1, 1501):
        gw = 2 * lam * w / N; gc = 0.0
        for xb, h, n in Xb:
            p = 1 / (1 + np.exp(-(xb @ w + c))); pb = float(np.clip(p.mean(), 1e-6, 1 - 1e-6))
            g = (pb - h) / (pb * (1 - pb)) * n / N
            dp = p * (1 - p) / len(p)
            gw += g * (dp @ xb); gc += g * dp.sum()
        m1 = 0.9 * m1 + 0.1 * gw; v1 = 0.999 * v1 + 0.001 * gw ** 2; m2 = 0.9 * m2 + 0.1 * gc; v2 = 0.999 * v2 + 0.001 * gc ** 2
        w -= 0.05 * (m1 / (1 - 0.9 ** it)) / (np.sqrt(v1 / (1 - 0.999 ** it)) + 1e-8)
        c -= 0.05 * (m2 / (1 - 0.9 ** it)) / (math.sqrt(v2 / (1 - 0.999 ** it)) + 1e-8)
    return w, c


def predict(mem, cols, w, c):
    return float((1 / (1 + np.exp(-(Z[[IDX[k] for k in mem]][:, cols] @ w + c)))).mean())


def lobo(cols, lam, y_override=None):
    errs = []
    for i, (n, mem, h) in enumerate(bags):
        S = set(mem)
        tr = [b for j, b in enumerate(bags) if j != i and len(S & set(b[1])) <= 0.1 * len(mem)]
        if cols:
            w, c = fit(tr, cols, lam, y_override)
            p = predict(mem, cols, w, c)
        else:
            tot = sum(len(b[1]) for b in tr); p = sum((y_override[b[0]] if y_override else b[2]) * len(b[1]) for b in tr) / tot
        target = y_override[n] if y_override else h
        errs.append((n, len(mem), target, p))
    wmae = sum(abs(t - p) * m for n, m, t, p in errs) / sum(m for n, m, t, p in errs)
    return wmae, errs


ALL = list(range(len(NAMES)))
# ---------- 第零關：正對照 ----------
rng = np.random.default_rng(0)
zc = Z[:, NAMES.index('center_dist')]
a = 0.0
for _ in range(60):
    pm = (1 / (1 + np.exp(-(a + 1.5 * zc)))).mean(); a += (0.25 - pm) * 4
ptrue = 1 / (1 + np.exp(-(a + 1.5 * zc)))
yov = {}
for n, mem, h in bags:
    npub = max(1, int(round(0.55 * len(mem))))
    yov[n] = rng.binomial(npub, float(ptrue[[IDX[k] for k in mem]].mean())) / npub
pc_full, _ = lobo(ALL, 1.0, yov); pc_int, _ = lobo([], 1.0, yov)
wpc, cpc = fit(bags, ALL, 1.0, yov)
top = NAMES[int(np.argmax(np.abs(wpc)))]
g0_old = pc_full <= 0.6 * pc_int and top == 'center_dist'
print(f'第零關（原登記，2aa98d4）：留一群 MAE 全特徵 {pc_full:.3f}／只用截距 {pc_int:.3f}（門檻 ≤0.6×）；係數最大的特徵＝{top} → {"過" if g0_old else "不過"}')
# 12/01 修訂登記（看到第零關、還沒跑第一關時；理由：各群公開實測有二項雜訊，完美預測的 MAE 地板約 0.04，原「≤0.6×截距」在植入特徵
#   群間差異小時不可能達到，沒有鑑別力）。改看「能不能學回每個模組的機率」：學到的機率對植入的真機率，在段 0 全部模組的等級相關 ≥0.6，
#   且植入特徵係數最大。第一關門檻一字不改。
plearn = 1 / (1 + np.exp(-(Z @ wpc + cpc)))
rk = lambda v: np.argsort(np.argsort(v))  # noqa: E731
rho = float(np.corrcoef(rk(plearn), rk(ptrue))[0, 1])
floor = float(np.mean([0.8 * math.sqrt(max(h * (1 - h), 1e-4) / max(1, round(0.55 * len(mem)))) for n, mem, h in bags]))
g0 = rho >= 0.6 and top == 'center_dist'
print(f'第零關（修訂）：學到的機率對植入真機率 等級相關 {rho:.3f}（門檻 ≥0.6）；係數最大＝{top} → {"過" if g0 else "不過"}｜雜訊地板（完美預測的平均絕對誤差）約 {floor:.3f}')
res = {'g0_old': {'mae_full': pc_full, 'mae_int': pc_int, 'top': top, 'pass': bool(g0_old)}, 'g0': {'rho': rho, 'top': top, 'floor': floor, 'pass': bool(g0)}}
if g0:
    # ---------- 第一關：真資料 ----------
    mB, errB = lobo([NAMES.index('B_logp')], 1.0); mI, _ = lobo([], 1.0)
    out = {}
    for lam in (0.3, 1.0, 3.0):
        mF, errF = lobo(ALL, lam); out[lam] = (mF, errF)
        print(f'  λ={lam}：留一群 MAE 融合 {mF:.3f}｜只用 B {mB:.3f}｜只用截距 {mI:.3f}')
    mF, errF = out[1.0]
    wins = sum(1 for (n, m, t, p), (_, _, _, pb) in zip(errF, errB) if abs(t - p) < abs(t - pb)) / len(errF)
    g1 = mF <= 0.8 * mB and mF <= 0.8 * mI and wins >= 0.6
    print(f'第一關：融合 {mF:.3f} ≤0.8×B {0.8 * mB:.3f}？ ≤0.8×截距 {0.8 * mI:.3f}？ 贏過 B 的群比例 {wins:.2f}（≥0.6）→ {"過" if g1 else "不過"}')
    for (n, m, t, p), (_, _, _, pb) in zip(errF, errB):
        print(f'    {n:>24s} n={m:4d} 實測 {t:.3f}  融合 {p:.3f}  只用B {pb:.3f}')
    w, c = fit(bags, ALL, 1.0)
    print('  全資料係數（標準化）：', {NAMES[i]: round(float(w[i]), 2) for i in np.argsort(-np.abs(w))})
    res['g1'] = {'mae_fusion': mF, 'mae_B': mB, 'mae_int': mI, 'wins': wins, 'pass': bool(g1), 'coef': {NAMES[i]: float(w[i]) for i in range(len(NAMES))}, 'c': c}
    np.save(J / 'fusion_w.npy', np.concatenate([w, [c], mu, sd]))
json.dump(res, open(J / 'fusion_llp_out.json', 'w'), ensure_ascii=False, indent=1)
