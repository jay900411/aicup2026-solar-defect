# 本機（純 Python，11/29 檢查第 2 點）：段 0「喊熱點」改在名次空間量，加 2f 正對照（唯一在段 0 實測有判斷力的合成臂，v33a）與現行 B。
# 每個打分者：全部段 0 模組上的名次（三種子平均百分位，localize_out.json；現行 B 用 test_B_fp32.json 自己排）。
#   AUC 旗標對沒旗標；前 1052 名（旗標數）裡沒旗標的個數；沒旗標模組名次的 p99；和現行 B 的名次相關。
import json, os, pathlib, statistics
T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'
d = json.loads((J / 'localize_out.json').read_text(encoding='utf-8'))
keys = d['seg0_keys']; R = {k: v for k, v in d['seg0_ranks'].items()}
src = (J / 'seg0_flags_arm_run_d.py').read_text(encoding='utf-8')
FLAGS = set(json.loads(src.split('FLAGS = json.loads(r"""')[1].split('""")')[0]))
B = json.loads((T / 'v17/fp32/test_B_fp32.json').read_text())


def midrank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for t in range(i, j + 1):
            r[o[t]] = (i + j) / 2.0
        i = j + 1
    return r


b = [float(B[k.split('|')[0]][k.split('|')[1]]) for k in keys]
R['現行B'] = [x / (len(b) - 1) for x in midrank(b)]
isf = [k in FLAGS for k in keys]; nf = sum(isf)


def auc(r):
    rr = midrank(r); n1 = nf; n0 = len(r) - nf
    s1 = sum(x for x, f in zip(rr, isf) if f) + n1  # 名次從 1 起算
    return (s1 - n1 * (n1 + 1) / 2) / (n1 * n0)


def corr(a, c):
    ma, mc = statistics.mean(a), statistics.mean(c)
    num = sum((x - ma) * (y - mc) for x, y in zip(a, c))
    return num / (sum((x - ma) ** 2 for x in a) * sum((y - mc) ** 2 for y in c)) ** 0.5


rows = []
for n in ('現行B', '1b', 'arm1all', '2r4', '2f', '2gsx', '2gsxb', '4x'):
    r = R[n]
    top = sorted(range(len(r)), key=lambda i: -r[i])[:nf]
    unf = sorted(x for x, f in zip(r, isf) if not f)
    rows.append((n, round(auc(r), 3), sum(1 for i in top if not isf[i]), round(unf[int(0.99 * (len(unf) - 1))], 3), round(corr(r, R['現行B']), 3)))
print('段 0 模組', len(keys), '旗標', nf)
print('打分者    AUC旗標對沒旗標  前1052名裡沒旗標  沒旗標名次p99  和現行B名次相關')
for x in rows:
    print('%-8s %10.3f %14d %14.3f %14.3f' % x)
(J / 'seg0_rankspace_out.json').write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')
