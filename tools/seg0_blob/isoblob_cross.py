# 本機：孤立亮斑分數 B（isoblob）與亮斑位置，和各已量群交叉（描述用，不是關卡；群是別的挑選者挑的）。
import json, pathlib, statistics, collections
J = pathlib.Path(__file__).resolve().parent
D = json.loads((J / 'isoblob_out.json').read_text()); F = D['flags']; q = D['unflagged_q']
Wf = json.loads((J / 'flag_white_feats.json').read_text())
ring = json.loads((J / 'darkframe_out.json').read_text(encoding='utf-8'))['ring']
rk2f = json.loads((J / 'arm2f_flag_rank.json').read_text(encoding='utf-8'))
L = lambda f, k: set(json.loads((J / f).read_text(encoding='utf-8'))[k])  # noqa: E731
rm70, keep54 = L('v33a_sets.json', 'remove'), L('v33a_sets.json', 'keep')
g226, g43, g84 = L('v33b_sets.json', 'remove'), L('v33c_sets.json', 'remove'), L('v34a_sets.json', 'remove')
S = json.loads((J / 'v34cd_sets.json').read_text())
allf = set(F); rest = allf - rm70 - keep54 - g226 - g43


def zone(x, y):
    if x >= 66.7:
        return '右緣欄'
    if x < 13.3:
        return '左緣欄'
    if y < 12.8 or y >= 115.2:
        return '短邊中點' if abs(x - 40) < 10 else '短邊其他'
    return '內部'


framed = lambda k: ring[k]['score'] >= 8 or rk2f[k] >= 0.8  # noqa: E731
print('沒旗標模組的 B 分位數：', q)
print('%-24s %4s %7s %6s %6s %6s | 位置（B≥p90 的）' % ('群', '個數', 'B 中位', '<p50', '<p90', '≥p99'))
groups = (('v33a 被拔 70（實測 0.17）', rm70), ('v33a 留下 54（推算約 0.8）', keep54), ('v33c 的 43（實測 0.68）', g43), ('226 全部（實測 0.39）', g226),
          ('  v34a 的 84', g84), ('  v34c 的 57', set(S['v34c'])), ('  其餘 142', g226 - g84), ('其餘 659（近期沒量）', rest))
for name, s in groups:
    s = sorted(s); b = [F[k][0] for k in s]
    z = collections.Counter(zone(F[k][1], F[k][2]) for k in s if F[k][0] >= q['90'])
    print('%-24s %4d %7.1f %6.2f %6.2f %6.2f | %s' % (name, len(s), statistics.median(b), sum(x < q['50'] for x in b) / len(b), sum(x < q['90'] for x in b) / len(b), sum(x >= q['99'] for x in b) / len(b), dict(z.most_common())))


def auc(a, b):
    n = 0.0
    for x in a:
        for y in b:
            n += 1.0 if x > y else 0.5 if x == y else 0.0
    return n / (len(a) * len(b))


print('B 的 AUC：43 對 70 = %.3f（完美預測器上限約 0.755）；54 對 70 = %.3f；43 對 226 = %.3f（上限約 0.645）' % (
    auc([F[k][0] for k in g43], [F[k][0] for k in rm70]), auc([F[k][0] for k in keep54], [F[k][0] for k in rm70]), auc([F[k][0] for k in g43], [F[k][0] for k in g226])))
# 現行旗標裡：沒方框、B 低於沒旗標模組的 p50／p75／p90、右側沒有大片白（O<12）的個數與落點
cur = [k for k in F if k not in rm70]
for p in ('50', '75', '90'):
    c = [k for k in cur if not framed(k) and F[k][0] < q[p]]
    c2 = [k for k in c if Wf[k][3] < 12]
    print('現行沒方框且 B<p%s：%d 個（在 226：%d、在 43：%d、其餘：%d）；再要求右側沒有 ≥12 px 白塊：%d 個（226：%d、43：%d、其餘：%d）' % (
        p, len(c), sum(k in g226 for k in c), sum(k in g43 for k in c), sum(k in rest for k in c), len(c2), sum(k in g226 for k in c2), sum(k in g43 for k in c2), sum(k in rest for k in c2)))
print('被拔 70 個裡 B<p50／<p75／<p90：', [sum(F[k][0] < q[p] for k in rm70) for p in ('50', '75', '90')])
print('43 個裡 B<p50／<p75／<p90：', [sum(F[k][0] < q[p] for k in g43) for p in ('50', '75', '90')])
