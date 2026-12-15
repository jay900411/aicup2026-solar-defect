# 本機：VLM 重問的補充讀數（不看新資料，只拆已有結果）：兩種語序各自的關卡數字、第 4 關在窄範圍上的問題。
import json, pathlib, statistics, collections
J = pathlib.Path(__file__).resolve().parent
D = json.loads((J / 'vlm_ud2_result_full.json').read_text()); S = D['scores']


def auc(a, b):
    n = 0.0
    for x in a:
        for y in b:
            n += 1.0 if x > y else 0.5 if x == y else 0.0
    return round(n / (len(a) * len(b)), 3)


def rk(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v)
    for j, i in enumerate(o):
        r[i] = j
    return r


def spearman(a, b):
    ra, rb = rk(a), rk(b); ma, mb = statistics.mean(ra), statistics.mean(rb)
    return round(sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5, 3)


N = len(D['prem_meta']); allx = range(N)
T = collections.defaultdict(list)
for t in S:
    if t.startswith('T|'):
        T[t.split('|')[1]].append(t)
for q in ('sqA', 'sqB', 'stA', 'stB'):
    z = {t: v[q][0] for t, v in S.items()}
    P = lambda v: [z[f'P|{n}|{v}'] for n in allx]  # noqa: E731
    Z = lambda names: [z[t] for n in names for t in T[n]]  # noqa: E731
    print(q, '：帶框對圓團 %.3f、方塊對圓團 %.3f、帶框對方塊 %.3f｜G01＋G02 熱點對正常 %.3f、對 G10 亮斑 %.3f｜G03 熱點對正常 %.3f｜G04 熱點對正常 %.3f｜來回對原始彩色 Spearman %.3f｜沒畫的 z 標準差 %.2f、帶框 %.2f' % (
        auc(P('framed'), P('blob')), auc(P('core'), P('blob')), auc(P('framed'), P('core')), auc(Z(['G01_hot', 'G02_hot']), Z(['G01_norm', 'G02_norm'])), auc(Z(['G01_hot', 'G02_hot']), Z(['G10_spot'])),
        auc(Z(['G03_hot']), Z(['G03_norm'])), auc(Z(['G04_hot']), Z(['G04_norm'])), spearman(P('orig'), P('raw')), statistics.pstdev(P('orig')), statistics.pstdev(P('framed'))))
zsq = {t: (v['sqA'][0] + v['sqB'][0]) / 2 for t, v in S.items()}
o = [zsq[f'P|{n}|orig'] for n in allx]; r = [zsq[f'P|{n}|raw'] for n in allx]
d = [a - b for a, b in zip(r, o)]
print('方塊題（兩語序平均）：沒旗標 300 片 來回 z 的標準差 %.2f、原始彩色 %.2f、兩者差的標準差 %.2f；全部旗標 z 的標準差 %.2f；帶框方塊 z 的標準差 %.2f' % (
    statistics.pstdev(o), statistics.pstdev(r), statistics.pstdev(d), statistics.pstdev([zsq[t] for t in S if t.startswith('F|')]), statistics.pstdev([zsq[f'P|{n}|framed'] for n in allx])))
print('  同一片「來回 對 原始彩色」判定相同（都 >0 或都 ≤0）的比例 %.3f；沒畫判是的比例：來回 %.3f、原始彩色 %.3f' % (
    sum((a > 0) == (b > 0) for a, b in zip(o, r)) / N, sum(a > 0 for a in o) / N, sum(b > 0 for b in r) / N))
