# 本機：段 0 全部 v25 旗標（1,052）的逐旗標特徵表（描述用）：舊 VLM 8B 分數、模板殘差 rz、c05、孤立亮斑 B 與位置、方框、框內亮點、細長度、所屬已量群。
import os
import json, pathlib, collections, statistics
T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'
A = json.loads((T / 'v17/resid_all.json').read_text(encoding='utf-8'))
R = {f'{s}|{int(i)}': v for s, rec in A['feats'].items() for i, v in rec.items()}
c05 = {f'{x[0]}|{int(x[1])}' for x in A['c05']}
vlm = json.loads((T / 'vlm_ir_full_out.json').read_text(encoding='utf-8'))['scores']
V = {f'{pathlib.Path(k).stem}|{i}': float(x) for k, v in vlm.items() for i, x in enumerate(v)}
D = json.loads((J / 'isoblob_out.json').read_text()); F = D['flags']; q = D['unflagged_q']
ring = json.loads((J / 'darkframe_out.json').read_text(encoding='utf-8'))['ring']
rk2f = json.loads((J / 'arm2f_flag_rank.json').read_text(encoding='utf-8'))
ins = json.loads((J / 'inside_spot.json').read_text(encoding='utf-8'))
E = json.loads((J / 'flag_elong.json').read_text())
L = lambda f, k: set(json.loads((J / f).read_text(encoding='utf-8'))[k])  # noqa: E731
rm70, keep54 = L('v33a_sets.json', 'remove'), L('v33a_sets.json', 'keep')
g226, g43, g84 = L('v33b_sets.json', 'remove'), L('v33c_sets.json', 'remove'), L('v34a_sets.json', 'remove')


def zone(x, y):
    if x >= 66.7:
        return 'R'
    if x < 13.3:
        return 'L'
    if y < 12.8 or y >= 115.2:
        return 'M' if abs(x - 40) < 10 else 'S'
    return 'I'


tab = {}
for k in F:
    grp = 'rm70' if k in rm70 else 'keep54' if k in keep54 else 'g84' if k in g84 else 'g142' if k in g226 else 'g43' if k in g43 else 'rest'
    tab[k] = {'grp': grp, 'vlm': V.get(k), 'rz': (R[k][1] if k in R else None), 'c05': k in c05, 'B': F[k][0], 'zone': zone(F[k][1], F[k][2]),
              'framed': bool(ring[k]['score'] >= 8 or rk2f[k] >= 0.8), 'rk2f': rk2f[k], 'prom': float(ins[k][0]), 'elong': E[k][0]}
json.dump(tab, open(J / 'feat_table.json', 'w'))
n = len(tab); print('旗標', n, '；有舊 VLM 分數', sum(v['vlm'] is not None for v in tab.values()), '；有 rz', sum(v['rz'] is not None for v in tab.values()), '；c05', sum(v['c05'] for v in tab.values()))
order = ('rm70', 'keep54', 'g43', 'g84', 'g142', 'rest')
hit = {'rm70': '實測 0.17', 'keep54': '推算約 0.8', 'g43': '實測 0.68', 'g84': '226 的一部分（226 實測 0.39）', 'g142': '226 的一部分', 'rest': '推算 0.62～0.73'}
print('%-7s %4s %5s %8s %8s %8s %8s %7s %7s' % ('群', '個數', 'c05', 'VLM中位', 'VLM<0.2', 'VLM<0.5', 'rz中位', 'B中位', '方框'))
for g in order:
    ks = [k for k in tab if tab[k]['grp'] == g]; vv = [tab[k]['vlm'] for k in ks if tab[k]['vlm'] is not None]; rr = [tab[k]['rz'] for k in ks if tab[k]['rz'] is not None]
    print('%-7s %4d %5.2f %8.2f %8.2f %8.2f %8.2f %7.1f %7.2f  %s' % (g, len(ks), sum(tab[k]['c05'] for k in ks) / len(ks), statistics.median(vv), sum(x < 0.2 for x in vv) / len(vv), sum(x < 0.5 for x in vv) / len(vv),
                                                                    statistics.median(rr), statistics.median(tab[k]['B'] for k in ks), sum(tab[k]['framed'] for k in ks) / len(ks), hit[g]))
# 其餘 659 個（近期沒量）拆開看：c05 × 方框 × 舊 VLM 帶
rest = [k for k in tab if tab[k]['grp'] == 'rest']
band = lambda v: 'na' if v is None else '<0.2' if v < 0.2 else '0.2-0.5' if v < 0.5 else '0.5-0.8' if v < 0.8 else '>=0.8'  # noqa: E731
print('其餘 659：c05 × 方框 × 舊 VLM 帶 的個數')
cnt = collections.Counter((tab[k]['c05'], tab[k]['framed'], band(tab[k]['vlm'])) for k in rest)
for key in sorted(cnt):
    print('  c05=%s 方框=%s VLM %s：%d' % (key[0], key[1], key[2], cnt[key]))
cur = [k for k in tab if tab[k]['grp'] != 'rm70']
print('現行 982 個裡：非 c05、沒方框、舊 VLM<0.5：', sum(1 for k in cur if not tab[k]['c05'] and not tab[k]['framed'] and tab[k]['vlm'] is not None and tab[k]['vlm'] < 0.5),
      '；其中 B<p90：', sum(1 for k in cur if not tab[k]['c05'] and not tab[k]['framed'] and tab[k]['vlm'] is not None and tab[k]['vlm'] < 0.5 and tab[k]['B'] < q['90']))
print('現行裡 c05：', sum(tab[k]['c05'] for k in cur), '；非 c05：', sum(not tab[k]['c05'] for k in cur))
