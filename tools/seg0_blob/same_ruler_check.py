# 本機（12/01）：同一把尺比較——06:41 的紀錄認為段 0 量過的群直接訓練的小分類器（以下稱「群訓練分類器」）是第一個在旗標內有跨群判斷力的，
#   但 B、2f 從沒在同一把尺上量過。這裡用同樣兩把尺量 B（現行分類器）與 2f（合成臂，三種子名次平均）：
#   (1) 跨群：groupsplit_control.py 的兩個評估集（B 半熱點對 B 半亮正常、A 半熱點對 A 半亮正常；同實體不跨）的 AUC；
#       B、2f 沒用這些群訓練，所以兩個評估集都算樣本外（但部分群本來就是 B 或 2f 挑的，會把它們灌高）。
#   (2) 17 個中間命中群（0.35～0.6）：群平均分數對實測命中的等級相關。
#   群訓練分類器在 (1) 用 c243d24 登記後跑出的數（A→B 三種子 0.679／0.746／0.637、B→A 0.707／0.711／0.714），(2) 用 poolcnn_scores.json。
#   (3)～(5)（ce12a04 之後查核時補加）：兩堆各有幾個在 v25 段 0 的 1,052 個旗標裡，B、2f 直接打「熱點堆評估部分 對 亮正常堆評估部分」
#   （第二階段 200 步試跑裡合成圖 0.503 那次用的同一對）；v45a 挑的 60 個和 B、2f、v43a 有多少重疊、亮點在切片哪一側、涵蓋幾片實體板子。
import json
import os
import pathlib
import statistics

W = pathlib.Path(__file__).resolve().parents[2]
src = (W / 'tools/seg0_blob/fusion_llp.py').read_text(encoding='utf-8')
g = {'__name__': 'fl', '__file__': str(W / 'tools/seg0_blob/fusion_llp.py')}
exec(compile(src[:src.index('ALL = list(range(len(NAMES)))')], 'fusion_llp_prefix', 'exec'), g)
bags, Bsc = g['bags'], g['B']
T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'
# 2f：三種子各自在段 0 全部模組的名次，平均
S = json.loads((J / 'seg0_all_ef.json').read_text(encoding='utf-8'))
objs = json.loads((J / 'seg0_objs.json').read_text(encoding='utf-8'))
okeys = [f"{pathlib.Path(o[0]).stem}|{o[1]}" for o in objs]


def rank01(a):
    o = sorted(range(len(a)), key=lambda i: a[i]); r = [0.0] * len(a)
    for n, i in enumerate(o):
        r[i] = n / (len(a) - 1)
    return r


R2f = dict(zip(okeys, [statistics.fmean(z) for z in zip(*[rank01(S[f'Fs{s}']) for s in '012'])]))
D = json.loads((J / 'poolcnn_scores.json').read_text())
PC = {k: statistics.fmean(v) for k, v in zip(D['keys'], D['scores'])}
SC = {'B（現行分類器）': Bsc, '2f（合成臂）': R2f, '群訓練分類器': PC}
# (1) 跨群評估集（同 groupsplit_control.py）
HOT_A = ['v18_rmframe201', 'v29a', 'v29d']; HOT_B = ['v33c_g43', 'v36b60', 'v42a_edge30']
low_groups = sorted(n for n, mem, h in bags if h <= 0.35)
LOW_A = low_groups[0::2]; LOW_B = low_groups[1::2]
mem = {n: set(m) for n, m, h in bags}
amb = set().union(*(mem[n] for n in HOT_A + HOT_B)) & set().union(*(mem[n] for n in LOW_A + LOW_B))
half = lambda gs: set().union(*(mem[n] for n in gs)) - amb  # noqa: E731
hA, hB, lA, lB = half(HOT_A), half(HOT_B), half(LOW_A), half(LOW_B)
cross = (hA | lA) & (hB | lB)
hA, hB, lA, lB = hA - cross, hB - cross, lA - cross, lB - cross
cl = json.loads((T / 'v17/rankens/research_20261113/seg0_clusters_r08.json').read_text(encoding='utf-8'))['clusters']
ent = {f'{pathlib.Path(k).stem}|{int(i)}': f'e{ci}' for ci, m_ in enumerate(cl) for k, i in m_}
E = lambda s: {ent.get(k, k) for k in s}  # noqa: E731
eA, eB = E(hA | lA), E(hB | lB)
sets = {'評估在 B 半（A 半訓練）': ([k for k in hB if ent.get(k, k) not in eA], [k for k in lB if ent.get(k, k) not in eA]),
        '評估在 A 半（B 半訓練）': ([k for k in hA if ent.get(k, k) not in eB], [k for k in lA if ent.get(k, k) not in eB])}


def auc(pos, neg):
    v = pos + neg; o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for t in range(i, j + 1):
            r[o[t]] = (i + j) / 2 + 1
        i = j + 1
    return (sum(r[:len(pos)]) - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


print('(1) 跨群評估集 AUC（熱點群成員 對 亮正常群成員）')
for nm, (ph, pl) in sets.items():
    row = []
    for sn, sc in SC.items():
        if sn == '群訓練分類器':
            continue
        a = [sc[k] for k in ph if k in sc]; b = [sc[k] for k in pl if k in sc]
        row.append(f'{sn} {auc(a, b):.3f}（{len(a)} 對 {len(b)}）')
    print('   ', nm, '｜', '；'.join(row))
print('    群訓練分類器：評估在 B 半 0.679／0.746／0.637（平均 0.687）；評估在 A 半 0.707／0.711／0.714（平均 0.711）')
# 哪些低群本來就是 B 或 2f 挑的（會把它們在 (1) 灌高）
print('    低群名單：A 半', LOW_A, '｜B 半', LOW_B)
# (2) 中間命中群
mid = [(n, m, h) for n, m, h in bags if 0.35 < h < 0.6]


def spearman(x, y):
    a, b = rank01(x), rank01(y); ma, mb = statistics.fmean(a), statistics.fmean(b)
    return sum((p - ma) * (q - mb) for p, q in zip(a, b)) / (sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b)) ** 0.5


print(f'(2) {len(mid)} 個中間命中群：群平均分數對實測命中的等級相關')
for sn, sc in SC.items():
    ms, hs = [], []
    for n, m, h in mid:
        v = [sc[k] for k in m if k in sc]
        if len(v) >= 10:
            ms.append(statistics.fmean(v)); hs.append(h)
    print(f'    {sn}：{spearman(ms, hs):+.3f}（{len(ms)} 群）')
# (3) 兩堆在旗標內外
ft = json.loads((J / 'feat_table.json').read_text())
P = json.loads((J / 'gan_pools.json').read_text())
hot_all = P['hot_tr'] + P['hot_ho']; low_all = P['low_tr'] + P['low_ho']
print('(3) 熱點堆 %d 個，其中在 v25 段 0 旗標內 %d；亮正常堆 %d 個，旗標內 %d' % (len(hot_all), sum(k in ft for k in hot_all), len(low_all), sum(k in ft for k in low_all)))
# (4) B、2f 直接打熱點堆評估部分對亮正常堆評估部分；再只看旗標內
for sn in ('B（現行分類器）', '2f（合成臂）'):
    sc = SC[sn]
    a = [sc[k] for k in P['hot_ho'] if k in sc]; b = [sc[k] for k in P['low_ho'] if k in sc]
    a2 = [sc[k] for k in hot_all if k in sc and k in ft]; b2 = [sc[k] for k in low_all if k in sc and k in ft]
    print(f'(4) {sn}：熱點堆評估 對 亮正常堆評估 {auc(a, b):.3f}（{len(a)} 對 {len(b)}）｜只看旗標內（兩堆全部）{auc(a2, b2):.3f}（{len(a2)} 對 {len(b2)}）')
# (5) v45a 的 60 個
sel = json.loads((J / 'v45a_selected.json').read_text())['selected']
v43 = set(json.loads((J / 'v43a_selected.json').read_text())['selected'])
UP = pathlib.Path.home() / 'Downloads/aicup_upload'
v39 = json.loads((UP / 'v39a_v35d_plus_v38c_seg0boxes/submission.json').read_bytes().decode('utf-8'))
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
seg0 = {pathlib.Path(f).stem for s in segs if s['seg'] == 0 for f in s['frames']}
cur = [f'{pathlib.Path(k).stem}|{j}' for k, v in v39.items() if '/IR/' in k and pathlib.Path(k).stem in seg0 for j, o in enumerate(v) if o['label'] == 'hotspot']
hi = set().union(*(set(m) for n, m, h in bags if h >= 0.6)); lo = set().union(*(set(m) for n, m, h in bags if h <= 0.35))
excl = set(hot_all) | set(low_all) | (hi & lo)
fresh = [k for k in cur if k not in excl]
assert len(fresh) == 316 and set(sel) <= set(fresh)
print('(5) 可挑的 316 個裡，群訓練分類器 對 B 的等級相關 %+.3f、對 2f %+.3f' % (spearman([PC[k] for k in fresh], [Bsc[k] for k in fresh]), spearman([PC[k] for k in fresh], [R2f[k] for k in fresh])))
lowB = set(sorted(fresh, key=lambda k: Bsc[k])[:60]); low2f = set(sorted(fresh, key=lambda k: R2f[k])[:60])
print('    v45a 的 60 個：和 B 最低 60 重疊 %d、和 2f 最低 60 重疊 %d、和 v43a 的 60 重疊 %d（隨機約 %.1f）' % (len(set(sel) & lowB), len(set(sel) & low2f), len(set(sel) & v43), 60 * 60 / 316))
import collections  # noqa: E402
print('    亮點在切片哪一側（feat_table zone）：v45a 60', dict(collections.Counter(ft[k]['zone'] for k in sel if k in ft)), '｜可挑 316', dict(collections.Counter(ft[k]['zone'] for k in fresh if k in ft)))
print('    涵蓋實體板子：v45a 60 → %d 片；可挑 316 → %d 片' % (len({ent.get(k, k) for k in sel}), len({ent.get(k, k) for k in fresh})))
