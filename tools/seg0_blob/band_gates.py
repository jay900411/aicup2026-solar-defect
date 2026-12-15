# 本機：補旗標方向（沒旗標、有右緣直立亮帶）登記前的關卡讀數。
#   量尺＝v34d／v34k 同一把：細長度 ≥3 且半高熱區外接框中心 x ≥53.3（右三分之一）。
#   實體＝跨影格配對（seg0_dup_pairs_v2.json，r_desc ≥0.8，同 11/21 群集檢查）串起來的同一片模組。
import collections, json, os, pathlib, statistics
T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'
D = json.loads((J / 'band_all_out.json').read_text()); A = D['seg0']; TR = D['train']
objs = json.load(open(J / 'seg0_objs.json', encoding='utf-8'))
v25flag = {f"{pathlib.Path(o[0]).stem}|{o[1]}" for o in objs if o[4] == 1}
removed = set(json.loads((J / 'v34k_list.json').read_text())) | set(json.loads((J / 'v33a_sets.json').read_text(encoding='utf-8'))['remove'])
cur = v25flag - removed
assert len(cur) == 1052 - 167, len(cur)
cx = lambda f: (f[1] + f[3]) / 2  # noqa: E731
rb = lambda f: f[0] >= 3 and cx(f) >= 53.3  # noqa: E731
lb = lambda f: f[0] >= 3 and cx(f) < 26.7  # noqa: E731
# 實體
parent = {}


def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x


P = json.loads((T / 'v17/fp32/seg0_dup_pairs_v2.json').read_text(encoding='utf-8'))['pairs']
for p in P:
    if p.get('r_desc', 0) < 0.8:
        continue
    for i1, i2 in zip(p['i1'], p['i2']):
        a, b = find(f"{p['k1']}|{int(i1)}"), find(f"{p['k2']}|{int(i2)}")
        if a != b:
            parent[a] = b
ent = {k: find(k) for k in A}
members = collections.defaultdict(list)
for k, e in ent.items():
    members[e].append(k)
print('段 0 模組', len(A), '；實體', len(members), '；多於一個視角的實體', sum(len(v) > 1 for v in members.values()))
flag_ent = {ent[k] for k in cur}
unf = [k for k in A if k not in v25flag]
for name, ks in (('現行旗標', sorted(cur)), ('已拔掉的 167', sorted(removed)), ('沒旗標', unf)):
    r = [k for k in ks if rb(A[k])]; l = [k for k in ks if lb(A[k])]
    print('%-10s %5d 個：右緣亮帶 %d（%.1f%%）、左緣亮帶 %d（%.1f%%）' % (name, len(ks), len(r), 100 * len(r) / len(ks), len(l), 100 * len(l) / len(ks)))
r_unf = [k for k in unf if rb(A[k])]
same_ent = [k for k in r_unf if ent[k] in flag_ent]; new_ent = [k for k in r_unf if ent[k] not in flag_ent]
print('沒旗標的右緣亮帶', len(r_unf), '：同一片在別張已有旗標', len(same_ent), '、整片都沒旗標', len(new_ent), '（分屬', len({ent[k] for k in new_ent}), '片）')
s_meas = [A[k][6] for k in json.loads((J / 'v34k_sets.json').read_text())['right26']]
print('強度（峰值−中位數）：實測約 0.9 的右緣 26 個 中位 %.1f（p25 %.1f）；沒旗標右緣——同片已有旗標 中位 %.1f、整片沒旗標 中位 %.1f' % (
    statistics.median(s_meas), sorted(s_meas)[len(s_meas) // 4], statistics.median(A[k][6] for k in same_ent) if same_ent else float('nan'), statistics.median(A[k][6] for k in new_ent) if new_ent else float('nan')))
thr = sorted(s_meas)[len(s_meas) // 4]
strong_new = [k for k in new_ent if A[k][6] >= thr]
print('整片沒旗標、強度 ≥ 實測 26 個的第 25 百分位（%.1f）：%d 個、分屬 %d 片、%d 張影格' % (thr, len(strong_new), len({ent[k] for k in strong_new}), len({k.split('|')[0] for k in strong_new})))
# 訓練集官方標籤：同一把尺（右三分之一）與「任一側」（左或右三分之一）
print('訓練集（段 0 尺度模擬切片）：')
byg = collections.defaultdict(list)
for row in TR:
    byg[(row[0], row[1])].append(row)
for g in sorted({k[0] for k in byg}):
    h = byg.get((g, 'hotspot'), []); n = byg.get((g, 'solar_panel'), [])
    f = lambda rows, fn: sum(1 for r in rows if fn(r[4:]))  # noqa: E731
    if h:
        print('  %s 熱點 %d 列（%d 張影格）：右緣亮帶 %d、左緣 %d、任一側 %d ｜ 正常 %d 列：右緣 %d（%.1f%%）、左緣 %d（%.1f%%）' % (
            g, len(h), len({r[2] for r in h}), f(h, rb), f(h, lb), f(h, lambda x: rb(x) or lb(x)), len(n), f(n, rb), 100 * f(n, rb) / max(len(n), 1), f(n, lb), 100 * f(n, lb) / max(len(n), 1)))
    else:
        print('  %s（沒有熱點） 正常 %d 列：右緣亮帶 %d（%.1f%%）、左緣 %d（%.1f%%）' % (g, len(n), f(n, rb), 100 * f(n, rb) / max(len(n), 1), f(n, lb), 100 * f(n, lb) / max(len(n), 1)))
json.dump({'r_unf_new_ent': sorted(new_ent), 'r_unf_same_ent': sorted(same_ent), 'strong_new': sorted(strong_new), 'thr': thr}, open(J / 'band_gates.json', 'w'))
