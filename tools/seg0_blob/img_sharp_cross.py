# 本機：影格清晰度（S1 邊緣陡度、S2 模組內高頻／中頻比、S3 黑像素比例）和「該張旗標裡有方框的比例」、各已量群的關係（描述用）。
import json, pathlib, statistics, collections
J = pathlib.Path(__file__).resolve().parent
S = json.loads((J / 'img_sharp_out.json').read_text()); tab = json.loads((J / 'feat_table.json').read_text())
frames = sorted(S)
print('影格', len(frames), '；S1 分位（5/25/50/75/95）：', [round(sorted(S[f][0] for f in frames)[int(q * (len(frames) - 1))], 3) for q in (0.05, 0.25, 0.5, 0.75, 0.95)],
      '；S2：', [round(sorted(S[f][1] for f in frames)[int(q * (len(frames) - 1))], 3) for q in (0.05, 0.25, 0.5, 0.75, 0.95)])


def spearman(a, b):
    def rk(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for t in range(i, j + 1):
                r[o[t]] = (i + j) / 2.0
            i = j + 1
        return r
    ra, rb = rk(a), rk(b); ma, mb = statistics.mean(ra), statistics.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb)); den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else float('nan')


byf = collections.defaultdict(list)
for k, t in tab.items():
    byf[k.split('|')[0]].append(t)
fr = [f for f in frames if len(byf[f]) >= 4]
print('至少 4 個旗標的影格', len(fr), '；S1 與 S2 的相關', round(spearman([S[f][0] for f in frames], [S[f][1] for f in frames]), 3))
for name, i in (('S1', 0), ('S2', 1), ('S3', 2)):
    print(name, '對「該張旗標有方框的比例」Spearman', round(spearman([S[f][i] for f in fr], [sum(t['framed'] for t in byf[f]) / len(byf[f]) for f in fr]), 3),
          '；對該張旗標數', round(spearman([S[f][i] for f in frames], [len(byf[f]) for f in frames]), 3),
          '；對該張旗標孤立亮斑 B 中位', round(spearman([S[f][i] for f in fr], [statistics.median(t['B'] for t in byf[f]) for f in fr]), 3))
# 逐旗標：所在影格的清晰度名次（在 164 張裡）依群平均
rkS = {}
for i in (0, 1):
    o = sorted(frames, key=lambda f: S[f][i]); rkS[i] = {f: j / (len(o) - 1) for j, f in enumerate(o)}
print('%-8s %4s %10s %10s %8s' % ('群', '個數', 'S1 名次', 'S2 名次', '影格數'))
for g, h in (('rm70', '實測 0.17'), ('g84', ''), ('g142', ''), ('g43', '實測 0.68'), ('keep54', '推算約 0.8'), ('rest', '')):
    ks = [k for k in tab if tab[k]['grp'] == g]
    print('%-8s %4d %10.2f %10.2f %8d  %s' % (g, len(ks), statistics.mean(rkS[0][k.split('|')[0]] for k in ks), statistics.mean(rkS[1][k.split('|')[0]] for k in ks), len({k.split('|')[0] for k in ks}), h))
# 方框是否集中在少數影格：有方框旗標的影格數、前 10% 影格占了多少
fc = collections.Counter(k.split('|')[0] for k, t in tab.items() if t['framed']); tot = sum(fc.values())
top = sorted(fc.values(), reverse=True)
print('有方框的旗標', tot, '個，分布在', len(fc), '張影格；最多的 16 張（約 10%）占', round(sum(top[:16]) / tot, 2), '；沒有任何方框旗標的影格', len(frames) - len(fc))
# 依 S1 三等分：各等分裡旗標有方框的比例、沒方框旗標數
o = sorted(frames, key=lambda f: S[f][0]); n = len(o)
for name, part in (('S1 低 1/3', o[:n // 3]), ('中', o[n // 3:2 * n // 3]), ('高 1/3', o[2 * n // 3:])):
    ts = [t for f in part for t in byf[f]]
    print(name, '旗標', len(ts), '有方框比例', round(sum(t['framed'] for t in ts) / max(len(ts), 1), 2), '；rm70', sum(t['grp'] == 'rm70' for t in ts), 'g43', sum(t['grp'] == 'g43' for t in ts),
          'keep54', sum(t['grp'] == 'keep54' for t in ts), 'g84', sum(t['grp'] == 'g84' for t in ts), 'g142', sum(t['grp'] == 'g142' for t in ts))
