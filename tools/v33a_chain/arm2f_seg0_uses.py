# 本機（03:2x）：2f 在段 0 能做什麼——只讀、不組上傳檔。純 Python。
# (1) 旗標內最低 150（三種子名次平均）：暗環 ≥11 有幾個、組成虛無（格／批次知情）、已量批次成員、和臂 2／2d 最低 150 重疊、種子重疊。
# (2) 沒旗標的最前面（段 0 全部模組名次）：前 30／60 扣掉交界重複（同影格隔壁 ≤1.3 模組長邊已有旗標）後剩幾個、和 2d 那份重疊多少、種子重疊。
# (3) 31 號 H 排 12 個在 2e／2f 的旗標內名次（只當沒退步的檢查）。寫 arm2f_bottom150.json、arm2f_unflag_top.json。
import json, math, pathlib, statistics, collections, itertools
J = pathlib.Path(__import__('os').environ.get('AICUP_WORK', '.') + '/v20/hn_r1'); D = J.parent
S = json.loads((J / 'seg0_all_ef.json').read_text(encoding='utf-8')); S.update(json.loads((J / 'seg0_all_2d.json').read_text(encoding='utf-8')))
objs = json.loads((J / 'seg0_objs.json').read_text(encoding='utf-8'))
keys = [f"{pathlib.Path(o[0]).stem}|{o[1]}" for o in objs]; flag = [o[4] == 1 for o in objs]
ring = json.loads((J / 'darkframe_out.json').read_text(encoding='utf-8'))['ring']


def rank(a):
    o = sorted(range(len(a)), key=lambda i: a[i]); r = [0.0] * len(a)
    for k, i in enumerate(o):
        r[i] = k / (len(a) - 1)
    return r


fi = [i for i, f in enumerate(flag) if f]; fk = [keys[i] for i in fi]
def flag_mean(tag):
    return [statistics.fmean(z) for z in zip(*[rank([S[f'{tag}s{s}'][i] for i in fi]) for s in '012'])]
mF, mD, mA = flag_mean('F'), flag_mean('D'), flag_mean('A2')
bot = lambda m: [fk[i] for i in sorted(range(len(fk)), key=lambda i: (m[i], i))[:150]]  # noqa: E731
bF, bD, bA = bot(mF), bot(mD), bot(mA)
per = [set(fk[i] for i in sorted(range(len(fk)), key=lambda i: (rank([S[f'Fs{s}'][j] for j in fi])[i], i))[:150]) for s in '012']
cells = json.loads((D / 'cells_20261121.json').read_text(encoding='utf-8'))
cell_of = {f'{pathlib.Path(f).stem}|{int(i)}': c for c, mem in cells.items() for f, i in mem}
CR = {'D VLM 並排最不明顯': 0.80, 'A 重演最低': 0.53, 'B 沒入群': 0.50, 'VLM-128 成員': 0.25, 'R 多張熱板子其餘（k≥4）': 0.70, 'K 少張板子其餘（k=2–3）': 0.50, 'k=1 其餘': 0.50}
last = {}
for b in sorted(json.loads((D / 'bags_f0055.json').read_text(encoding='utf-8'))['bags'], key=lambda b: b['order']):
    if b['kind'] == 'remove' and b.get('rate') is not None:
        for x in b['remove']:
            fr, o = (x.split('|') if isinstance(x, str) else (x[0], x[1])); last[f'{pathlib.Path(fr).stem}|{int(o)}'] = (b['name'], float(b['rate']))
for name, fn, rate in (('v22a', 'v22a_rm_replay150_positions.json', 0.537), ('v22b', 'v22b_rm_unlinked144_positions.json', 0.502), ('v23c', 'v23c_positions.json', 0.49),
                       ('v29a', 'v29a_positions.json', 0.62), ('v29d', 'v29d_positions.json', 0.61), ('v31c', 'v31c_positions.json', 0.44)):
    P = json.loads((D / fn).read_text(encoding='utf-8')); P = (P.get('relabelled') or P.get('relabeled')) if isinstance(P, dict) else P
    for x in P:
        fr, o = (x.split('|') if isinstance(x, str) else (x[0], x[1])); last[f'{pathlib.Path(fr).stem}|{int(o)}'] = (name, rate)
nc = statistics.fmean(CR.get(cell_of.get(k, ''), 0.55) for k in bF)
nb = statistics.fmean((last[k][1] if k in last else CR.get(cell_of.get(k, ''), 0.55)) for k in bF)
print('(1) 2f 旗標內最低 150：暗環 ≥11 的 %d 個；組成虛無 照格 %.3f｜批次知情 %.3f' % (sum(ring[k]['score'] >= 11 for k in bF), nc, nb))
print('    已量批次成員', dict(collections.Counter(last[k][0] for k in bF if k in last).most_common(6)))
print('    和臂 2 最低 150 重疊 %d、和 2d 重疊 %d；種子兩兩重疊 %s（隨機約 21）' % (len(set(bF) & set(bA)), len(set(bF) & set(bD)), [len(a & b) for a, b in itertools.combinations(per, 2)]))
# (2)
allF = [statistics.fmean(z) for z in zip(*[rank(S[f'Fs{s}']) for s in '012'])]
allD = [statistics.fmean(z) for z in zip(*[rank(S[f'Ds{s}']) for s in '012'])]
by_frame = collections.defaultdict(list)
for o in objs:
    by_frame[pathlib.Path(o[0]).stem].append(o)
def adj(i):
    o = objs[i]; st = pathlib.Path(o[0]).stem
    return any(p[4] == 1 and p[1] != o[1] and math.hypot(p[2] - o[2], p[3] - o[3]) <= 1.3 * 61 for p in by_frame[st])
un = [i for i, f in enumerate(flag) if not f]
topF = sorted(un, key=lambda i: -allF[i]); topD = sorted(un, key=lambda i: -allD[i])
for N in (30, 60):
    tF = topF[:N]; clean = [i for i in tF if not adj(i)]
    print('(2) 2f 沒旗標前 %d：交界重複 %d 個、扣掉後剩 %d 個；和 2d 前 %d 重疊 %d（扣掉交界後和 2d 扣掉交界後重疊 %d）' % (
        N, N - len(clean), len(clean), N, len(set(tF) & set(topD[:N])), len(set(clean) & set(i for i in topD[:N] if not adj(i)))))
ptop = [set(sorted(un, key=lambda i: -S[f'Fs{s}'][i])[:50]) for s in '012']
print('    種子各自前 50 兩兩重疊', [len(a & b) for a, b in itertools.combinations(ptop, 2)])
print('    2f 名次 ≥0.99 的沒旗標：%d 個（已旗標 %d）' % (sum(1 for i in un if allF[i] >= 0.99), sum(1 for i in fi if allF[i] >= 0.99)))
# (3)
H12 = ['test_574|89', 'test_351|55', 'test_557|32', 'test_083|31', 'test_448|28', 'test_328|42', 'test_589|42', 'test_168|79', 'test_310|92', 'test_044|27', 'test_586|55', 'test_074|28']
mE = flag_mean('E'); idx = {k: i for i, k in enumerate(fk)}
print('(3) 31 號 H 排 12 個旗標內名次：2d %.2f、2e %.2f、2f %.2f（最低 2f %.2f）' % (statistics.fmean(mD[idx[k]] for k in H12), statistics.fmean(mE[idx[k]] for k in H12), statistics.fmean(mF[idx[k]] for k in H12), min(mF[idx[k]] for k in H12)))
(J / 'arm2f_bottom150.json').write_text(json.dumps(bF), encoding='utf-8')
(J / 'arm2f_unflag_top.json').write_text(json.dumps([[keys[i], round(allF[i], 4), bool(adj(i))] for i in topF[:60]]), encoding='utf-8')
(J / 'arm2f_flag_rank.json').write_text(json.dumps(dict(zip(fk, mF))), encoding='utf-8')
