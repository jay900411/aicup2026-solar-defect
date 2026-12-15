# 本機（12/02，先前「量完了」的計數有誤）：現行 782 個段 0 旗標依「格子 × 最後一次量到的群命中」分層，每層個數與基準命中，
#   旁邊列「各打分器量到過的落差」，看哪一層「基準 − 落差」能低於損益平衡 0.368。
#   落差（實測）：v33a（2f＋暗環，在自己的 v17_a 池子）約 0.24；v33b（同規則別的池子）0.05～0.11；v44a（g1 精修 2f）0.06～0.12；
#   v36a／v36b（4x、v2 合成模型，在 K／B／A 裡）約 0 或負。
# 另外（--probe）：產生遠端程式，用兩邊都是旗標的 DINOv2 探針打「不在探針訓練集裡的現行旗標」（中間那幾層都在樣本外），
#   再算中間層裡「探針和 2fganall 都排低」的個數（扣掉 v36a／v36b 已拿過的）。
import json
import os
import pathlib
import statistics
import sys
from collections import defaultdict

W = pathlib.Path(__file__).resolve().parents[2]
T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'
sys.path.insert(0, str(W / 'tools/seg0_blob'))
import v36a_null  # noqa: E402
src = (W / 'tools/seg0_blob/flag_only_pools.py').read_text(encoding='utf-8')
g = {'__name__': 'fop', '__file__': str(W / 'tools/seg0_blob/flag_only_pools.py')}
exec(compile(src[:src.index("S = json.loads((J / 'seg0_all_ef.json')")], 'flag_only_prefix', 'exec'), g)
cur, HIGH, LOW = g['cur'], g['HIGH'], g['LOW']
L = lambda n: set(json.loads((W / 'docs/ops' / n).read_text(encoding='utf-8')))  # noqa: E731
v35c, v36a, v36b = L('v35c_list_20261129.json'), L('v36a_list_20261129.json'), L('v36b_list_20261129.json')
last = dict(v36a_null.last)
for k in v36a - v35c:
    last[k] = ('v36a', 0.475)
for k in v36b - v35c:
    last[k] = ('v36b', 0.68)
for k in json.loads((J / 'v41a_selected.json').read_text(encoding='utf-8'))['crop_keys']:
    last[k] = ('v41a', 0.588)
for k in json.loads((J / 'edge_flags_v39a.json').read_text()):
    last[k] = ('v42a', 0.84)
for k in json.loads((J / 'v44a_selected.json').read_text())['selected']:
    last[k] = ('v44a', 0.53)


def stratum(k):
    if k in last:
        r = last[k][1]
        return '量過 ≥0.6' if r >= 0.6 else ('量過 0.36～0.6' if r > 0.36 else '量過 ≤0.36')
    return '沒量過'


cells = defaultdict(list)
for k in sorted(cur):
    cell = v36a_null.cell_of.get(k, '（不在格子表）')
    rate = last[k][1] if k in last else v36a_null.CR.get(cell, 0.55)
    cells[(stratum(k), cell)].append((k, rate))
print('層（最後一次量到的群命中 × 格子）：個數、基準命中（量過用群命中，沒量過用格子假設）')
order = ['量過 ≤0.36', '量過 0.36～0.6', '沒量過', '量過 ≥0.6']
for s in order:
    for (s2, cell), v in sorted(cells.items(), key=lambda t: t[0][1]):
        if s2 != s:
            continue
        b = statistics.fmean(r for k, r in v)
        flag = '；扣 0.24 後 %.2f、扣 0.12 後 %.2f' % (b - 0.24, b - 0.12)
        print(f'  {s}｜{cell}：{len(v)} 個，基準 {b:.2f}{flag}')
mid = [k for (s, cell), v in cells.items() if s in ('量過 0.36～0.6', '沒量過') for k, r in v]
print('中間（量過 0.36～0.6 或沒量過）共', len(mid), '個；其中在 v36a／v36b', sum(k in v36a or k in v36b for k in mid))
if len(sys.argv) > 1 and sys.argv[1] == '--probe':
    pool = sorted(k for k in cur if k not in HIGH)
    s = (J / 'v46a_probe_remote.py').read_text(encoding='utf-8')
    i0 = s.index('HIGH, LOW, POOL = (json.loads(x) for x in ')
    i1 = s.index('\n', i0)
    s = s[:i0] + 'HIGH, LOW, POOL = (json.loads(x) for x in ' + repr([json.dumps(sorted(HIGH)), json.dumps(sorted(LOW)), json.dumps(pool)]) + ')' + s[i1:]
    (J / 'flag_strata_probe_remote.py').write_text(s, encoding='utf-8')
    print('probe pool', len(pool), '→', J / 'flag_strata_probe_remote.py')
if len(sys.argv) > 1 and sys.argv[1] == '--both':
    D = json.loads((J / 'flag_strata_probe.json').read_text())['pool']
    Gs = json.loads((J / 'arm2fganall_seg0.json').read_text(encoding='utf-8')); gk = list(Gs)

    def rank01(a):
        o = sorted(range(len(a)), key=lambda i: a[i]); r = [0.0] * len(a)
        for n, i in enumerate(o):
            r[i] = n / (len(a) - 1)
        return r

    R2g = dict(zip(gk, [statistics.fmean(z) for z in zip(*[rank01([Gs[k][s] for k in gk]) for s in range(3)])]))
    cand = [k for k in mid if k in D and k in R2g and k not in v36a and k not in v36b]
    pr = dict(zip(cand, rank01([D[k] for k in cand]))); gr = dict(zip(cand, rank01([R2g[k] for k in cand])))
    for q in (0.25, 0.33, 0.5):
        both = [k for k in cand if pr[k] < q and gr[k] < q]
        base = statistics.fmean(last[k][1] if k in last else v36a_null.CR.get(v36a_null.cell_of.get(k, ''), 0.55) for k in both) if both else float('nan')
        print(f'中間層（扣 v36a／v36b）{len(cand)} 個裡，探針與 2fganall 都在最低 {int(q * 100)}%：{len(both)} 個，基準命中 {base:.2f}（隨機重疊約 {len(cand) * q * q:.0f}）')
    json.dump({'cand': cand, 'probe_rank': pr, 'g_rank': gr}, open(J / 'flag_strata_both.json', 'w'))
if len(sys.argv) > 1 and sys.argv[1] == '--mid2':
    # 只看「量過 0.36～0.6」那幾層（基準約 0.50），扣 v36a／v36b：各打分器最低 60 的基準命中與組成
    B2 = json.loads((J / 'flag_strata_both.json').read_text())
    pr, gr = B2['probe_rank'], B2['g_rank']
    m2 = [k for k in B2['cand'] if k in last and 0.36 < last[k][1] < 0.6]
    base_all = statistics.fmean(last[k][1] for k in m2)
    print(f'量過 0.36～0.6（扣 v36a／v36b）：{len(m2)} 個，基準 {base_all:.3f}')
    for name, key in (('2fganall 最低 60', lambda k: gr[k]), ('探針最低 60', lambda k: pr[k]), ('兩者名次平均最低 60', lambda k: pr[k] + gr[k])):
        sel = sorted(m2, key=key)[:60]
        from collections import Counter as _C
        print(f'  {name}：基準 {statistics.fmean(last[k][1] for k in sel):.3f}；來源群 {dict(_C(last[k][0] for k in sel).most_common(6))}')
