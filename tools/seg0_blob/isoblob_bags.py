# 本機：孤立亮斑 B 在歷次已量批次（加入／拿掉）上的群層級關係（描述用；群是各種挑選者挑的，分不開「特徵」和「挑法」）。
# 每批：段 0 成員的 B 在段 0 全部模組裡的百分位平均、B≥p95 的比例；對照該批實測命中。只列段 0 成員占 ≥70% 的批次。
import os
import bisect, json, pathlib, statistics
T = pathlib.Path(os.environ['AICUP_WORK']); D = T / 'v20'; J = D / 'hn_r1'
M = json.loads((J / 'isoblob_all_out.json').read_text())['mods']
allb = sorted(v[0] for v in M.values()); n = len(allb)
pct = lambda b: bisect.bisect_left(allb, b) / n  # noqa: E731
p95 = allb[int(0.95 * n)]
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))  # noqa: E731


def keyof(x):
    fr, o = (x.split('|') if isinstance(x, str) else (x[0], x[1])); return f'{stem(fr)}|{int(o)}'


rows = []
for b in sorted(load(D / 'bags_f0055.json')['bags'], key=lambda b: b['order']):
    if b.get('rate') is None:
        continue
    mem = [keyof(x) for x in (b.get('remove') or []) + (b.get('add') or [])]
    s0 = [k for k in mem if k in M]
    if len(mem) and len(s0) / len(mem) >= 0.7 and len(s0) >= 30:
        rows.append((b['name'], b['kind'], float(b['rate']), len(mem), s0))
for name, fn, rate in (('v22a', 'v22a_rm_replay150_positions.json', 0.537), ('v22b', 'v22b_rm_unlinked144_positions.json', 0.502), ('v23c', 'v23c_positions.json', 0.49),
                       ('v29a', 'v29a_positions.json', 0.62), ('v29d', 'v29d_positions.json', 0.61), ('v31c', 'v31c_positions.json', 0.44)):
    P = load(D / fn); P = (P.get('relabelled') or P.get('relabeled')) if isinstance(P, dict) else P
    mem = [keyof(x) for x in P]; s0 = [k for k in mem if k in M]
    rows.append((name, 'remove', rate, len(mem), s0))
L = lambda f, k: sorted(json.loads((J / f).read_text(encoding='utf-8'))[k])  # noqa: E731
rows += [('v33a_70', 'remove', 0.17, 70, L('v33a_sets.json', 'remove')), ('v33b_226', 'remove', 0.39, 226, L('v33b_sets.json', 'remove')), ('v33c_43', 'remove', 0.68, 43, L('v33c_sets.json', 'remove'))]
print('段 0 全部模組 B 的 p95 =', p95, '；模組數', n)
print('%-26s %-7s %6s %5s %5s %8s %8s' % ('批次', '種類', '命中', '成員', '段0', 'B百分位', 'B≥p95'))
xs, ys, zs = [], [], []
for name, kind, rate, nm, s0 in rows:
    mp = statistics.mean(pct(M[k][0]) for k in s0); hi = sum(M[k][0] >= p95 for k in s0) / len(s0)
    print('%-26s %-7s %6.2f %5d %5d %8.2f %8.2f' % (name, kind, rate, nm, len(s0), mp, hi))
    xs.append(mp); ys.append(rate); zs.append(hi)


def spearman(a, b):
    def rk(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v)
        for j, i in enumerate(o):
            r[i] = j
        return r
    ra, rb = rk(a), rk(b); ma, mb = statistics.mean(ra), statistics.mean(rb)
    return sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5


print('批次數', len(rows), '；命中對 B 百分位平均 Spearman %.2f；對 B≥p95 比例 %.2f' % (spearman(xs, ys), spearman(zs, ys)))
rem = [(x, y) for (nm_, kind, *_), x, y in zip(rows, xs, ys) if kind == 'remove']; add = [(x, y) for (nm_, kind, *_), x, y in zip(rows, xs, ys) if kind == 'add']
print('只看拿掉批次（%d 批）Spearman %.2f；只看加入批次（%d 批）Spearman %.2f' % (len(rem), spearman([a for a, _ in rem], [b for _, b in rem]), len(add), spearman([a for a, _ in add], [b for _, b in add]) if len(add) > 2 else float('nan')))
