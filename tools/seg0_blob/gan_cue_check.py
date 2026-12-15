# 本機（12/01）：44a 沒幫上忙——精修圖重訓的分類器（2fganall）有沒有保住 2f 唯一被實測證實的段 0 判斷？
#   段 0 唯一成功過的挑法是 v33a：2f 從 v17_a 池子挑的 70 個（實測命中 0.16～0.18），同池留下 54 個（約 0.8）；
#   v33c 是同樣 rz 低、2f 規則外的 43 個（0.66～0.70）。
#   在這兩對上比 2f（原配方，三種子名次平均）、2fganall（同配方只換 g1 精修圖）、B（現行分類器）的 AUC（「拔掉的」該排更低＝更不像熱點）。
#   注意：70 個是 2f 自己挑的，2f 在第一對上本來就會高（和挑選者一致）；這裡比的是 2fganall 有沒有保住 2f 的判斷。
#   完美預測器在第一對的上限：p1＝0.17（拔掉的命中）、p2＝0.8 → 0.8·0.83＋0.5·(0.17·0.8＋0.83·0.2)≈0.815。
import json
import math
import os
import pathlib
import statistics

T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'
W = pathlib.Path(__file__).resolve().parents[2]
S = json.loads((J / 'seg0_all_ef.json').read_text(encoding='utf-8'))
objs = json.loads((J / 'seg0_objs.json').read_text(encoding='utf-8'))
okeys = [f"{pathlib.Path(o[0]).stem}|{o[1]}" for o in objs]


def rank01(a):
    o = sorted(range(len(a)), key=lambda i: a[i]); r = [0.0] * len(a)
    for n, i in enumerate(o):
        r[i] = n / (len(a) - 1)
    return r


R2f = dict(zip(okeys, [statistics.fmean(z) for z in zip(*[rank01(S[f'Fs{s}']) for s in '012'])]))
G = json.loads((J / 'arm2fganall_seg0.json').read_text(encoding='utf-8'))
gk = list(G)
R2g = dict(zip(gk, [statistics.fmean(z) for z in zip(*[rank01([G[k][s] for k in gk]) for s in range(3)])]))
B = json.loads((J / 'b_seg0_scores.json').read_text())['scores']
v33a = json.loads((J / 'v33a_sets.json').read_text()); v33c = json.loads((J / 'v33c_sets.json').read_text())


def auc_low(rem, keep, sc):
    """拔掉的（rem）比留下的（keep）更不像熱點的機率（同分算一半）。"""
    a = [sc[k] for k in rem if k in sc]; b = [sc[k] for k in keep if k in sc]
    w = sum((x < y) + 0.5 * (x == y) for x in a for y in b)
    return w / (len(a) * len(b)), len(a), len(b)


for name, sc in (('2f（原配方）', R2f), ('2fganall（g1 精修圖）', R2g), ('B（現行）', B)):
    a1 = auc_low(v33a['remove'], v33a['keep'], sc)
    a2 = auc_low(v33a['remove'], v33c['remove'], sc)
    print(f'{name}：拔掉 70（0.17）對留下 54（0.8）{a1[0]:.3f}（{a1[1]} 對 {a1[2]}）｜拔掉 70 對 v33c 43（0.68）{a2[0]:.3f}（{a2[1]} 對 {a2[2]}）')
# 2fganall 和 2f 在段 0 旗標（v25 的 1,052 個）裡的名次相關
ft = json.loads((J / 'feat_table.json').read_text())
ks = [k for k in ft if k in R2f and k in R2g]
a, b = rank01([R2f[k] for k in ks]), rank01([R2g[k] for k in ks]); ma, mb = statistics.fmean(a), statistics.fmean(b)
rho = sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
print(f'旗標內（{len(ks)} 個）2f 對 2fganall 的名次相關 {rho:.3f}')
