# 本機（21:08 登記的臂 v2 上傳挑法；改自 make_v36a.py）：用法 make_v36b.py <case>；case＝a（v36a 還沒上傳：池子 192 個裡 v2 最低 80 個）或 b（v36a 已有分數：池子扣 v36a 的 80 個，剩 112 個裡 v2 最低 60 個）。
#   以下沿用 make_v36a.py 的說明：
#   打分：4x 全資料三個種子（seg0_flags_4x.json，由 seg0_flags_arm_run_d.py 4x 產生）在段 0 全部 v25 旗標的熱點 log 機率；
#         每個種子在旗標內排名（0～1），三種子平均（同 v34i 的做法）。
#   池子：pool_v36a.json（192 個；v35c 旗標 ∩ 格 K/B/A/k=1/VLM-128，扣最早出現 v5c 與右緣 26）。
#   挑法：池子裡 4x 名次平均最低的 80 個 → v36a 名單＝v35c 的 200 個＋這 80 個（交給 build_v34x.py 組檔）。
#   同時印：兩種組成虛無（v36a_null.py）、挑出那 80 個的格／批次來源組成、對照（池子裡最高 30 個）的虛無。
import json, os, pathlib, statistics, sys
J = pathlib.Path(os.environ['AICUP_WORK']) / 'v20/hn_r1'; W = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(J))
from v36a_null import nulls, cell_of  # noqa: E402
N = 80
CASE = sys.argv[1]; assert CASE in ('a', 'b')
d = json.loads((J / 'seg0_flags_v2.json').read_text(encoding='utf-8'))
src = (J / 'seg0_flags_arm_run_d.py').read_text(encoding='utf-8')
FLAGS = json.loads(src.split('FLAGS = json.loads(r"""')[1].split('""")')[0])
assert sorted(d['seeds']) == ['0', '1', '2'], d['seeds'].keys()


def rk(v):  # 同分用平均名次（分數存 8 位小數，seg0_flags_arm_run_d8.py）
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for t in range(i, j + 1):
            r[o[t]] = ((i + j) / 2.0) / (len(v) - 1)
        i = j + 1
    return r


R = [rk(d['seeds'][s]) for s in ('0', '1', '2')]
m = {k: statistics.mean(x) for k, x in zip(FLAGS, zip(*R))}
pool = json.loads((J / 'pool_v36a.json').read_text(encoding='utf-8'))['pool']
miss = [k for k in pool if k not in m]
assert not miss, ('pool keys without 4x score', len(miss), miss[:5])
v36a80 = set(json.loads((J / 'v36a_sets.json').read_text(encoding='utf-8'))['low80'])
if CASE == 'b':
    pool = [k for k in pool if k not in v36a80]; N = 60
print('case', CASE, '池子', len(pool), '挑', N, '；和 v36a 那 80 個重疊（case a 時）會在下面印')
order = sorted(pool, key=lambda k: m[k])
low, high = order[:N], order[-30:][::-1]
print('最低', N, '個和 v36a 的 80 個重疊', len(set(low) & v36a80))
v35c = json.loads((W / 'docs/ops/v35c_list_20261129.json').read_text(encoding='utf-8'))
assert len(v35c) == 200 and not (set(low) & set(v35c))
cellc = lambda ks: {c: sum(cell_of.get(k) == c for k in ks) for c in sorted({cell_of.get(k) for k in ks})}  # noqa: E731
print('池子', len(pool), '；挑最低', N, '；名次範圍 %.3f～%.3f（池子中位 %.3f）' % (m[low[0]], m[low[-1]], statistics.median(m[k] for k in pool)))
print('最低', N, '的虛無', json.dumps(nulls(low), ensure_ascii=False))
print('最低', N, '的格', cellc(low))
print('對照：最高 30 的虛無', json.dumps(nulls(high), ensure_ascii=False))
print('種子間一致：最低 80 在各種子池內名次的中位數', [round(statistics.median(sorted(pool, key=lambda k: R[i][FLAGS.index(k)]).index(x) / (len(pool) - 1) for x in low), 3) for i in range(3)])
base = set(v35c) if CASE == 'a' else set(v35c)  # case b 的底（v35c 或 v36a）在組檔時另外決定
(J / f'v36b{CASE}_list.json').write_text(json.dumps(sorted(base | set(low))), encoding='utf-8')
(J / f'v36b{CASE}_sets.json').write_text(json.dumps({'low': low, 'high30': high, 'pool': pool, 'rank': {k: m[k] for k in pool}}, ensure_ascii=False), encoding='utf-8')
print('wrote', f'v36b{CASE}_list.json', len(base | set(low)))
