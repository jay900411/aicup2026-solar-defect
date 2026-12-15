# 經 stdin 送到 5090（只算，不讀寫任何檔）：熱點上傳聯立的線性規劃，求現行各格「公開命中」與「拿掉的增益」的上下界。
# 變數：每張影格 q_i∈[0,1]（公開與否，放寬成連續）；每個 atom 的 s_a＝公開真熱點的 IoU 和（時期 2 的框）；G＝公開真值熱點數。
#   p_a＝Σ_i Q[a,i]·q_i（atom a 的公開物件數）；限制 0 ≤ s_a ≤ wcap·p_a。
# 每份上傳 U：F_U·(G + Σ_a m_{U,a} p_a) − 2ρ_e·Σ_a m_{U,a} s_a ＝ e⁺ − e⁻（ρ_2＝1；ρ_1＝F(v12B)/F(v13_geoB)，兩份熱點集合相同）。
# 每類影格的 Σq 在 pf·n ± z·√(n·pf·(1−pf)) 內。先求最小鬆弛 Σ(e⁺+e⁻)，再在「鬆弛 ≤ 最小值＋0.5」裡對每個目標求 min／max。
# 目標的「命中」＝s_C ÷ (0.94·Σ pf·n)（和歷次換算同一個定義）；「損益平衡−命中」＝(F_cur·p_C − 2·s_C) ÷ (2·0.94·Σ pf·n)，>0 表示拿掉會加分。
import json, math, sys
import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, csr_matrix, vstack
D = json.loads(r"""__DATA__""")
print('scipy', scipy.__version__, file=sys.stderr)
UPS = D['uploads']; AT = D['atoms']; TG = D['targets']; IM = D['images']
nU, nA, nI = len(UPS), len(AT), len(IM)
names = [u['name'] for u in UPS]
F = np.array([u['F'] for u in UPS]); era = np.array([u['era'] for u in UPS])
n = np.array([a['n'] for a in AT], dtype=float)
cls = [a['cls'] for a in AT]; icls = [im['cls'] for im in IM]
rho1 = F[names.index('v12B_fullopt')] / F[names.index('v13_geoB')]
F_cur = F[names.index('v34k')]
Q = lil_matrix((nA, nI))
for a, at in enumerate(AT):
    for i, c in at['imgs']:
        Q[a, i] = c
Q = csr_matrix(Q)
Mup = [np.array([at['m'][u] for at in AT], dtype=float) for u in range(nU)]
out = {'rho1': round(float(rho1), 5), 'runs': []}
for conv, PF in (('f0 0.55／fg 0.37', {'seg0': 0.55, 'other': 0.40, 'gray': 0.37}), ('f0 0.62／fg 0.32', {'seg0': 0.62, 'other': 0.40, 'gray': 0.32})):
    pf = np.array([PF[c] for c in cls])
    for z in (1.0, 2.0, 3.0):
        wcap = 0.96
        NV = nI + nA + 1 + 2 * nU
        iQ, iS, iG, iEp, iEm = 0, nI, nI + nA, nI + nA + 1, nI + nA + 1 + nU
        lb = np.zeros(NV); ub = np.full(NV, np.inf)
        ub[iQ:iQ + nI] = 1.0; ub[iS:iS + nA] = wcap * n; lb[iG] = 300; ub[iG] = 700
        Aeq = lil_matrix((nU, NV)); beq = np.zeros(nU)
        for u in range(nU):
            r = 1.0 if era[u] == 2 else rho1
            Nui = Q.T.dot(Mup[u])  # 每張影格裡 U 的熱點數
            for i in np.nonzero(Nui)[0]:
                Aeq[u, iQ + i] = F[u] * Nui[i]
            for a in np.nonzero(Mup[u])[0]:
                Aeq[u, iS + a] = -2 * r
            Aeq[u, iG] = F[u]; Aeq[u, iEp + u] = -1; Aeq[u, iEm + u] = 1
        Aub = lil_matrix((nA + 7, NV)); bub = np.zeros(nA + 7)
        Qd = Q.tolil()
        # 命中數不超過公開真值數：所有曾標物件（彼此是不同模組）的真熱點 IoU 和 ≤ wcap·G
        Aub[nA + 6, iS:iS + nA] = 1.0; Aub[nA + 6, iG] = -wcap
        for a in range(nA):
            Aub[a, iS + a] = 1
            for i, c in zip(Qd.rows[a], Qd.data[a]):
                Aub[a, iQ + i] = -wcap * c
        row = nA
        for c in ('seg0', 'other', 'gray'):
            idx = [i for i in range(nI) if icls[i] == c]
            if not idx:
                continue
            mu = PF[c] * len(idx); sdc = math.sqrt(len(idx) * PF[c] * (1 - PF[c]))
            for i in idx:
                Aub[row, iQ + i] = 1; Aub[row + 1, iQ + i] = -1
            bub[row] = mu + z * sdc; bub[row + 1] = -(mu - z * sdc); row += 2
        keep = list(range(row)) + [nA + 6]
        Aub = csr_matrix(Aub[keep]); bub = bub[keep]; Aeq = csr_matrix(Aeq)
        bnds = list(zip(lb, ub))
        c0 = np.zeros(NV); c0[iEp:] = 1.0
        r0 = linprog(c0, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bnds, method='highs')
        if r0.status != 0:
            out['runs'].append({'conv': conv, 'z': z, 'status': r0.message}); continue
        slack = float(r0.fun)
        resid = {names[u]: round(float(r0.x[iEp + u] - r0.x[iEm + u]), 3) for u in range(nU) if abs(r0.x[iEp + u] - r0.x[iEm + u]) > 1e-3}
        row_s = np.zeros(NV); row_s[iEp:] = 1.0
        Aub2 = vstack([Aub, csr_matrix(row_s)]).tocsr(); bub2 = np.append(bub, slack + 0.5)
        res = {'conv': conv, 'z': z, 'min_slack': round(slack, 3), 'G_at_fit': round(float(r0.x[iG]), 1), 'resid_nonzero': resid, 'targets': {}}
        cg = np.zeros(NV); cg[iG] = 1.0
        g_lo = linprog(cg, A_ub=Aub2, b_ub=bub2, A_eq=Aeq, b_eq=beq, bounds=bnds, method='highs')
        g_hi = linprog(-cg, A_ub=Aub2, b_ub=bub2, A_eq=Aeq, b_eq=beq, bounds=bnds, method='highs')
        res['G_range'] = [round(float(g_lo.fun), 1) if g_lo.status == 0 else None, round(float(-g_hi.fun), 1) if g_hi.status == 0 else None]
        for tname, tidx in TG.items():
            tidx = np.array(tidx)
            Ep = float((pf[tidx] * n[tidx]).sum())
            pC = Q[tidx].sum(axis=0).A1  # 目標 C 在每張影格的物件數
            vals = {}
            for oname in ('hit', 'D'):
                cvec = np.zeros(NV)
                if oname == 'hit':
                    cvec[iS + tidx] = 1.0 / (0.94 * Ep)
                else:
                    cvec[iQ:iQ + nI] = F_cur * pC / (2 * 0.94 * Ep); cvec[iS + tidx] = -1.0 / (0.94 * Ep)
                lo_r = linprog(cvec, A_ub=Aub2, b_ub=bub2, A_eq=Aeq, b_eq=beq, bounds=bnds, method='highs')
                hi_r = linprog(-cvec, A_ub=Aub2, b_ub=bub2, A_eq=Aeq, b_eq=beq, bounds=bnds, method='highs')
                vals[oname] = [round(float(lo_r.fun), 3) if lo_r.status == 0 else None, round(float(-hi_r.fun), 3) if hi_r.status == 0 else None]
            res['targets'][tname] = {'n': int(n[tidx].sum()), 'hit_range': vals['hit'], 'breakeven_minus_hit_range': vals['D']}
        out['runs'].append(res)
        print(conv, z, 'slack', round(slack, 3), file=sys.stderr)
print(json.dumps(out, ensure_ascii=False))
