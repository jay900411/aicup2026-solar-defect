# 本機：v37（看分數前定的挑法，22:4x 起寫進 submissions.md 登記）——v35c 拿掉的「另外 103 個」（實測 0.354～0.356）裡，
# 臂 v3 最像熱點的 50 個放回（＝從 v35c 的 200 個拿掉名單移除）。
# 分數：v3 全資料三個種子，段 0 旗標 8 位小數的熱點對數機率；旗標內（1,052 個）名次、同分取平均，三種子平均；名次越高越像熱點。
import json, os, pathlib, statistics
T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))  # noqa: E731
src = (J / 'seg0_flags_arm_run_d.py').read_text(encoding='utf-8')
FLAGS = json.loads(src.split('FLAGS = json.loads(r"""')[1].split('""")')[0])
K = 50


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


d = load(J / 'seg0_flags_v3.json'); seeds = sorted(d['seeds'])
R = {s: dict(zip(FLAGS, rk(d['seeds'][s]))) for s in seeds}
mr = {k: statistics.mean(R[s][k] for s in seeds) for k in FLAGS}
v34d = set(load(J / 'v34d_list.json')); v34i = set(load(J / 'v34i_list.json'))
o103 = sorted(set(load(J / 'v33b_sets.json')['remove']) - v34d - v34i)
v35c = load(J / 'v35c_list.json')
assert len(o103) == 103 and set(o103) <= set(v35c) and len(v35c) == 200
back = sorted(o103, key=lambda k: -mr[k])[:K]
stay = [k for k in o103 if k not in back]
print('放回 %d 個：v3 平均名次 %.3f～%.3f（中位 %.3f）；留在外面 53 個中位 %.3f' % (K, min(mr[k] for k in back), max(mr[k] for k in back), statistics.median(mr[k] for k in back), statistics.median(mr[k] for k in stay)))
for s in seeds:
    top = set(sorted(o103, key=lambda k: -R[s][k])[:K])
    print('種子', s, '自己的前 50 和三種子平均的前 50 重疊', len(top & set(back)))
lst = sorted(set(v35c) - set(back))
(J / 'v37_list.json').write_text(json.dumps(lst), encoding='utf-8')
(J / 'v37_sets.json').write_text(json.dumps({'back': back, 'stay': stay, 'pool': o103}, ensure_ascii=False), encoding='utf-8')
print('wrote v37_list.json', len(lst))
