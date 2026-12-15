# 本機（12/01）：診斷——段 0「標不標」是不是主要取決於影格（標註者逐張的鬆緊），而不是模組外觀？
# 緣起：融合判斷器（fusion_llp.py，b8dc2cb）第零關過、第一關不過：模組層級特徵合起來，留一群誤差 0.145，不比只用 B（0.138）好，
#   離雜訊地板 0.047 很遠。
# 做法：同一批 36 群（重用 fusion_llp.py 的群與特徵），群標籤學習（LLP），比較「只用截距」「只用 B」「只用影格效應」「影格效應＋B」
#   的留一群加權 MAE；影格效應＝每張影格一個傾向值（L2 往 0 收縮，λf）。留一群時，和被留群成員重疊 >10% 的群一起拿掉（同 fusion_llp）。
# 判讀（寫在執行前；這是診斷，不直接拿來組檔）：
#   只用影格效應（λf＝1）的 MAE ≤ 0.8×只用 B → 影格層級的鬆緊是主要因素之一，接著查它和看得到的影格特徵（旗標數、亮度、位置）有沒有關係
#   （私有影格沒有實測，只有能從影像算出的影格特徵才轉移得到私有）；> 0.8× → 影格效應不是主要因素。
import importlib.util
import json
import math
import os
import pathlib
import sys

import numpy as np

W = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('fl', W / 'tools/seg0_blob/fusion_llp.py')
src = (W / 'tools/seg0_blob/fusion_llp.py').read_text(encoding='utf-8')
cut = src.index('ALL = list(range(len(NAMES)))')  # 只執行特徵與群的建立，不跑原本的兩關
g = {'__name__': 'fl', '__file__': str(W / 'tools/seg0_blob/fusion_llp.py')}
exec(compile(src[:cut], 'fusion_llp_prefix', 'exec'), g)
KEYS, Z, IDX, bags, fit_lin = g['KEYS'], g['Z'], g['IDX'], g['bags'], g['fit']
frames = sorted({k.split('|')[0] for k in KEYS}); FI = {f: i for i, f in enumerate(frames)}
fr_of = np.array([FI[k.split('|')[0]] for k in KEYS])
bcol = g['NAMES'].index('B_logp')
print('影格', len(frames), '｜群', len(bags))


def fit(bag_list, use_frame, use_B, lamf, iters=1500):
    u = np.zeros(len(frames)); wb = 0.0; c = 0.0
    Xb = [(np.array([IDX[k] for k in mem]), h, len(mem)) for n, mem, h in bag_list]
    N = sum(n for _, _, n in Xb)
    mu_, vu, mb, vb, mc, vc = np.zeros(len(frames)), np.zeros(len(frames)), 0.0, 0.0, 0.0, 0.0
    for it in range(1, iters + 1):
        gu = 2 * lamf * u / N if use_frame else np.zeros(len(frames)); gb = 0.0; gc = 0.0
        for idx, h, n in Xb:
            s = np.full(len(idx), c) + (u[fr_of[idx]] if use_frame else 0) + (wb * Z[idx, bcol] if use_B else 0)
            p = 1 / (1 + np.exp(-s)); pb = float(np.clip(p.mean(), 1e-6, 1 - 1e-6))
            gg = (pb - h) / (pb * (1 - pb)) * n / N
            dp = p * (1 - p) / len(p)
            if use_frame:
                np.add.at(gu, fr_of[idx], gg * dp)
            if use_B:
                gb += gg * float(dp @ Z[idx, bcol])
            gc += gg * dp.sum()
        for name in ('u', 'b', 'c'):
            pass
        if use_frame:
            mu_ = 0.9 * mu_ + 0.1 * gu; vu = 0.999 * vu + 0.001 * gu ** 2
            u -= 0.05 * (mu_ / (1 - 0.9 ** it)) / (np.sqrt(vu / (1 - 0.999 ** it)) + 1e-8)
        if use_B:
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb ** 2
            wb -= 0.05 * (mb / (1 - 0.9 ** it)) / (math.sqrt(vb / (1 - 0.999 ** it)) + 1e-8)
        mc = 0.9 * mc + 0.1 * gc; vc = 0.999 * vc + 0.001 * gc ** 2
        c -= 0.05 * (mc / (1 - 0.9 ** it)) / (math.sqrt(vc / (1 - 0.999 ** it)) + 1e-8)
    return u, wb, c


def lobo(use_frame, use_B, lamf):
    errs = []
    for i, (n, mem, h) in enumerate(bags):
        S = set(mem)
        tr = [b for j, b in enumerate(bags) if j != i and len(S & set(b[1])) <= 0.1 * len(mem)]
        u, wb, c = fit(tr, use_frame, use_B, lamf)
        idx = np.array([IDX[k] for k in mem])
        s = c + (u[fr_of[idx]] if use_frame else 0) + (wb * Z[idx, bcol] if use_B else 0)
        errs.append((n, len(mem), h, float((1 / (1 + np.exp(-s))).mean())))
    return sum(abs(t - p) * m for n, m, t, p in errs) / sum(m for n, m, t, p in errs), errs


mI, _ = lobo(False, False, 1.0)
mB, eB = lobo(False, True, 1.0)
out = {'intercept': mI, 'B': mB}
for lamf in (0.3, 1.0, 3.0):
    mF, eF = lobo(True, False, lamf); mFB, _ = lobo(True, True, lamf)
    out[f'frame_l{lamf}'] = mF; out[f'frameB_l{lamf}'] = mFB
    print(f'λf={lamf}：只用影格效應 {mF:.3f}｜影格效應＋B {mFB:.3f}｜只用 B {mB:.3f}｜只用截距 {mI:.3f}')
verdict = out['frame_l1.0'] <= 0.8 * mB
print('判讀（λf＝1）：只用影格效應', round(out['frame_l1.0'], 3), '≤ 0.8×只用 B', round(0.8 * mB, 3), '？→', '影格是主要因素之一' if verdict else '影格效應不是主要因素')
J = pathlib.Path(os.environ['AICUP_WORK']) / 'v20/hn_r1'
json.dump(out, open(J / 'frame_effect_out.json', 'w'), indent=1)
