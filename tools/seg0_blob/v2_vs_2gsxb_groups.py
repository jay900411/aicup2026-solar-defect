# 本機（純 Python；v36b 結果後的診斷）：v2 和 2gsxb 在段 0 已知群上的名次差；v36b 那 60 個在兩個模型裡的名次。
#   名次：旗標內（1052 個）三種子平均百分位，同分取平均（v2 用 seg0_flags_v2.json；2gsxb 用 arm2gsxb_flag_rank.json）。
import json, os, pathlib, statistics
T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'
src = (J / 'seg0_flags_arm_run_d.py').read_text(encoding='utf-8')
FLAGS = json.loads(src.split('FLAGS = json.loads(r"""')[1].split('""")')[0])


def rk(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for t in range(i, j + 1):
            r[o[t]] = ((i + j) / 2.0) / (len(v) - 1)
        i = j + 1
    return r


def seeds_rank(fn):
    d = json.loads((J / fn).read_text())
    R = [rk(d['seeds'][s]) for s in sorted(d['seeds'])]
    return {k: statistics.mean(r[i] for r in R) for i, k in enumerate(FLAGS)}


v2 = seeds_rank('seg0_flags_v2.json'); x4 = seeds_rank('seg0_flags_4x.json')
gs = json.loads((J / 'arm2gsxb_flag_rank.json').read_text())
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
cells = json.loads((T / 'v20' / 'cells_20261121.json').read_text(encoding='utf-8'))
dcell = {f'{stem(f)}|{int(i)}' for f, i in cells['D VLM 並排最不明顯']}
K = json.loads((J / 'v34k_sets.json').read_text())
rm70 = set(json.loads((J / 'v33a_sets.json').read_text())['remove'])
sel60 = json.loads((J / 'v36bb_sets.json').read_text(encoding='utf-8'))['low']
sel80 = json.loads((J / 'v36a_sets.json').read_text(encoding='utf-8'))['low80']
groups = {'右緣直立亮帶 26（約 0.9）': set(K['right26']), '左緣亮帶 37（約 0.3）': set(K['left37']), 'D 群（0.82）': dcell, 'v33a 拔的 70（0.17）': rm70,
          'v36b 挑的 60（實測 0.66～0.70）': set(sel60), 'v36a 挑的 80（實測 0.47～0.48）': set(sel80), '全部旗標': set(FLAGS)}
print('%-30s %5s %8s %8s %8s %12s' % ('群', '個數', '2gsxb', '4x', 'v2', 'v2 比 2gsxb 低的比例'))
for n, S in groups.items():
    S = [k for k in S if k in v2 and k in gs]
    print('%-30s %5d %8.3f %8.3f %8.3f %12.2f' % (n, len(S), statistics.median(gs[k] for k in S), statistics.median(x4[k] for k in S), statistics.median(v2[k] for k in S),
                                                 sum(v2[k] < gs[k] for k in S) / len(S)))
