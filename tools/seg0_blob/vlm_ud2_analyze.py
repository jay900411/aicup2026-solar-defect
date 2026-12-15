# 本機：VLM 重問（04:50 登記）的判讀——四道關卡＋只報不判的讀數。
import json, pathlib, statistics, collections
J = pathlib.Path(__file__).resolve().parent
raw = (J / 'vlm_ud2_wait_out.txt').read_text(encoding='utf-8')
D = json.loads(raw[raw.index('RESULT ') + 7:])
(J / 'vlm_ud2_result_full.json').write_text(json.dumps(D, ensure_ascii=False), encoding='utf-8')
S = D['scores']
zsq = {t: (v['sqA'][0] + v['sqB'][0]) / 2 for t, v in S.items()}; zst = {t: (v['stA'][0] + v['stB'][0]) / 2 for t, v in S.items()}
mass = [v[q][1] for v in S.values() for q in ('sqA', 'sqB', 'stA', 'stB')]


def auc(a, b):
    n = 0.0
    for x in a:
        for y in b:
            n += 1.0 if x > y else 0.5 if x == y else 0.0
    return round(n / (len(a) * len(b)), 3)


def rk(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for t in range(i, j + 1):
            r[o[t]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rk(a), rk(b); ma, mb = statistics.mean(ra), statistics.mean(rb)
    return round(sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5, 3)


print('項目數', len(S), '；秒', D['seconds'], '；「是＋否」機率和 平均 %.4f 最小 %.4f' % (statistics.mean(mass), min(mass)), '；z32 對 z16 最大差', D['z32_vs_z16_maxdiff'])
tags = list(S)
print('兩種語序的 Spearman：方塊題', spearman([S[t]['sqA'][0] for t in tags], [S[t]['sqB'][0] for t in tags]), '長條題', spearman([S[t]['stA'][0] for t in tags], [S[t]['stB'][0] for t in tags]),
      '；方塊題對長條題', spearman([zsq[t] for t in tags], [zst[t] for t in tags]))
# ---- 關卡 1：方塊題正對照 ----
N = len(D['prem_meta']); edge = [m['edge'] for m in D['prem_meta']]
P = lambda z, v, idx: [z[f'P|{n}|{v}'] for n in idx]  # noqa: E731
allx = list(range(N)); inner = [n for n in allx if not edge[n]]; edg = [n for n in allx if edge[n]]
print('—— 關卡 1（方塊題正對照，%d 片；內部 %d、貼右緣 %d）' % (N, len(inner), len(edg)))
for name, idx in (('全部', allx), ('內部', inner), ('貼右緣', edg)):
    print('  %s：帶框對圓團 %.3f、只有方塊對圓團 %.3f、帶框對只有方塊 %.3f、帶框對沒畫 %.3f、圓團對沒畫 %.3f；z 中位 沒畫 %.2f 帶框 %.2f 方塊 %.2f 圓團 %.2f' % (
        name, auc(P(zsq, 'framed', idx), P(zsq, 'blob', idx)), auc(P(zsq, 'core', idx), P(zsq, 'blob', idx)), auc(P(zsq, 'framed', idx), P(zsq, 'core', idx)),
        auc(P(zsq, 'framed', idx), P(zsq, 'orig', idx)), auc(P(zsq, 'blob', idx), P(zsq, 'orig', idx)),
        statistics.median(P(zsq, 'orig', idx)), statistics.median(P(zsq, 'framed', idx)), statistics.median(P(zsq, 'core', idx)), statistics.median(P(zsq, 'blob', idx))))
g1 = auc(P(zsq, 'framed', allx), P(zsq, 'blob', allx)) >= 0.70 and auc(P(zsq, 'core', allx), P(zsq, 'blob', allx)) >= 0.60
print('  長條題在同一批（參考）：帶框對沒畫 %.3f、圓團對沒畫 %.3f' % (auc(P(zst, 'framed', allx), P(zst, 'orig', allx)), auc(P(zst, 'blob', allx), P(zst, 'orig', allx))))
# ---- 關卡 4：輸入一致 ----
c_sq = spearman(P(zsq, 'orig', allx), P(zsq, 'raw', allx)); c_st = spearman(P(zst, 'orig', allx), P(zst, 'raw', allx))
print('—— 關卡 4：色表來回 對 原始彩色 的 Spearman：方塊題 %.3f、長條題 %.3f；z 中位差（原始彩色−來回）方塊題 %.2f、長條題 %.2f；拉正相關中位 %.3f' % (
    c_sq, c_st, statistics.median(a - b for a, b in zip(P(zsq, 'raw', allx), P(zsq, 'orig', allx))), statistics.median(a - b for a, b in zip(P(zst, 'raw', allx), P(zst, 'orig', allx))),
    statistics.median(m['raw_corr'] for m in D['prem_meta'])))
g4 = c_sq >= 0.8 and c_st >= 0.8 and statistics.mean(mass) >= 0.9
# ---- 關卡 2、3：訓練集官方標籤 ----
T = collections.defaultdict(list)
for t in tags:
    if t.startswith('T|'):
        T[t.split('|')[1]].append(t)
print('—— 訓練集各組（列數／影格數）：', {k: (v['rows'], v['frames']) for k, v in D['train_meta'].items()})
print('  各組 z 中位（方塊題／長條題）：', {k: (round(statistics.median(zsq[t] for t in v), 2), round(statistics.median(zst[t] for t in v), 2)) for k, v in T.items()})
Z = lambda z, names: [z[t] for n in names for t in T[n]]  # noqa: E731
a21 = auc(Z(zsq, ['G01_hot', 'G02_hot']), Z(zsq, ['G01_norm', 'G02_norm'])); a22 = auc(Z(zsq, ['G01_hot', 'G02_hot']), Z(zsq, ['G10_spot']))
a3 = auc(Z(zst, ['G03_hot']), Z(zst, ['G03_norm']))
print('—— 關卡 2（方塊題）：G01＋G02 官方熱點 對 同航次一般正常 %.3f（門檻 0.80）；對 G10 有亮斑的正常 %.3f（門檻 0.70）' % (a21, a22))
print('—— 關卡 3（長條題）：G03 官方熱點 對 G03 一般正常 %.3f（門檻 0.80）' % a3)
print('  其他（只報）：方塊題 G02 熱點對 G02 有亮斑正常 %.3f、G03 熱點對 G03 正常 %.3f、G04 熱點對 G04 正常 %.3f、G10 有亮斑正常對 G10 一般正常 %.3f、G03 有亮斑正常對 G03 一般正常 %.3f' % (
    auc(Z(zsq, ['G02_hot']), Z(zsq, ['G02_spot'])), auc(Z(zsq, ['G03_hot']), Z(zsq, ['G03_norm'])), auc(Z(zsq, ['G04_hot']), Z(zsq, ['G04_norm'])),
    auc(Z(zsq, ['G10_spot']), Z(zsq, ['G10_norm'])), auc(Z(zsq, ['G03_spot']), Z(zsq, ['G03_norm']))))
print('  其他（只報）：長條題 G03 熱點對 G03 有亮斑正常 %.3f、G04 熱點對 G04 正常 %.3f、G01＋G02 熱點對同航次正常 %.3f；兩題取大 G03 熱點對正常 %.3f' % (
    auc(Z(zst, ['G03_hot']), Z(zst, ['G03_spot'])), auc(Z(zst, ['G04_hot']), Z(zst, ['G04_norm'])), auc(Z(zst, ['G01_hot', 'G02_hot']), Z(zst, ['G01_norm', 'G02_norm'])),
    auc([max(zsq[t], zst[t]) for t in T['G03_hot']], [max(zsq[t], zst[t]) for t in T['G03_norm']])))
g2 = a21 >= 0.80 and a22 >= 0.70; g3 = a3 >= 0.80
print('==== 關卡：1 %s、2 %s、3 %s、4 %s → 方塊題%s；長條題%s' % (g1, g2, g3, g4, '可用' if (g1 and g2 and g4) else '零樣本沒過', '可用' if (g3 and g4) else '零樣本沒過'))
# ---- 旗標（只報不判）----
tab = json.loads((J / 'feat_table.json').read_text()); keys = sorted(tab)
fsq = [zsq[f'F|{k}'] for k in keys]; fst = [zst[f'F|{k}'] for k in keys]
rsq = dict(zip(keys, [x / (len(keys) - 1) for x in rk(fsq)])); rst = dict(zip(keys, [x / (len(keys) - 1) for x in rk(fst)]))
print('—— 旗標（1,052 個）：方塊題 z 分位（5/25/50/75/95）', [round(sorted(fsq)[int(q * (len(fsq) - 1))], 2) for q in (0.05, 0.25, 0.5, 0.75, 0.95)], '不同值', len(set(fsq)),
      '；判「是」（z>0）比例 %.2f；長條題判是 %.2f' % (sum(x > 0 for x in fsq) / len(fsq), sum(x > 0 for x in fst) / len(fst)))
print('  旗標內 Spearman：方塊題對舊 VLM %.3f、對 2f %.3f、對孤立亮斑 B %.3f、對 rz %.3f；長條題對細長度 %.3f、對舊 VLM %.3f' % (
    spearman(fsq, [tab[k]['vlm'] for k in keys]), spearman(fsq, [tab[k]['rk2f'] for k in keys]), spearman(fsq, [tab[k]['B'] for k in keys]), spearman(fsq, [tab[k]['rz'] for k in keys]),
    spearman(fst, [tab[k]['elong'] for k in keys]), spearman(fst, [tab[k]['vlm'] for k in keys])))
print('  各群旗標內平均名次（方塊題／長條題）：')
for g, h in (('rm70', '實測 0.17'), ('g84', '未量'), ('g142', '未量'), ('g43', '實測 0.68'), ('keep54', '推算約 0.8'), ('rest', '推算 0.62～0.73')):
    ks = [k for k in keys if tab[k]['grp'] == g]
    print('    %-7s %4d  %.2f／%.2f  判是比例 %.2f  %s' % (g, len(ks), statistics.mean(rsq[k] for k in ks), statistics.mean(rst[k] for k in ks), sum(zsq[f'F|{k}'] > 0 for k in ks) / len(ks), h))
g43 = [k for k in keys if tab[k]['grp'] == 'g43']; rm70 = [k for k in keys if tab[k]['grp'] == 'rm70']
print('  方塊題 43 對 70 的 AUC %.3f（完美預測器上限約 0.755；兩群由 2f／rz／舊 VLM 挑出）；依舊 VLM 分層：70 個裡舊 VLM<0.2 的平均名次 %.2f、≥0.2 的 %.2f' % (
    auc([zsq[f'F|{k}'] for k in g43], [zsq[f'F|{k}'] for k in rm70]), statistics.mean(rsq[k] for k in rm70 if tab[k]['vlm'] < 0.2), statistics.mean(rsq[k] for k in rm70 if tab[k]['vlm'] >= 0.2)))
es = json.loads((J / 'elong_sets.json').read_text())
print('  78 號：下區 12 個 長條題名次平均 %.2f、方塊題 %.2f，上區 12 個 長條題 %.2f、方塊題 %.2f' % (
    statistics.mean(rst[k] for k in es['low12']), statistics.mean(rsq[k] for k in es['low12']), statistics.mean(rst[k] for k in es['top12']), statistics.mean(rsq[k] for k in es['top12'])))
cur = [k for k in keys if tab[k]['grp'] != 'rm70' and not tab[k]['framed']]
low = sorted(cur, key=lambda k: zsq[f'F|{k}'])
print('  現行沒方框旗標 %d 個；方塊題最低 60 個的落點：' % len(cur), dict(collections.Counter(tab[k]['grp'] for k in low[:60])), '；其中長條題判是（z>0）的', sum(zst[f'F|{k}'] > 0 for k in low[:60]),
      '；細長的', sum(tab[k]['elong'] >= 3 for k in low[:60]), '；和 v34e 重疊', len(set(low[:60]) & set(json.loads((J / 'v34e_list.json').read_text()))))
json.dump({'zsq': {k: zsq[f'F|{k}'] for k in keys}, 'zst': {k: zst[f'F|{k}'] for k in keys}}, open(J / 'vlm_ud2_flag_z.json', 'w'))
