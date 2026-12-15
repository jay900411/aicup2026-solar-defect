# 本機：VLM 多渲染一致性（05:05 補做登記）的判讀：各渲染兩兩 Spearman、拆半信度（Spearman-Brown）。
import itertools, json, pathlib, statistics, collections
J = pathlib.Path(__file__).resolve().parent
raw = (J / 'vlm_ud3_wait_out.txt').read_text(encoding='utf-8')
D = json.loads(raw[raw.index('RESULT ') + 7:]); S = D['scores']
(J / 'vlm_ud3_result_full.json').write_text(json.dumps(D, ensure_ascii=False), encoding='utf-8')
keys = sorted({t.split('|')[1] + '|' + t.split('|')[2] for t in S}); R = ('rt', 'rtl', 'raw', 'rawx')
z = lambda k, r, q: S[f'F|{k}|{r}'][q][0]  # noqa: E731


def rk(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v)
    for j, i in enumerate(o):
        r[i] = j
    return r


def sp(a, b):
    ra, rb = rk(a), rk(b); ma, mb = statistics.mean(ra), statistics.mean(rb)
    return sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5


print('旗標', len(keys), '；秒', D['seconds'], '；拉正相關中位', statistics.median(D['prem_meta'].values()))
for q in ('sqA', 'sqB', 'stA'):
    print(q, '各渲染兩兩 Spearman：', {f'{a}-{b}': round(sp([z(k, a, q) for k in keys], [z(k, b, q) for k in keys]), 3) for a, b in itertools.combinations(R, 2)},
          '；z 標準差', {r: round(statistics.pstdev([z(k, r, q) for k in keys]), 2) for r in R})
sq = lambda k, rs: statistics.mean(z(k, r, q) for r in rs for q in ('sqA', 'sqB'))  # noqa: E731
st = lambda k, rs: statistics.mean(z(k, r, 'stA') for r in rs)  # noqa: E731
for name, f in (('方塊題（兩語序平均）', sq), ('長條題', st)):
    hs = []
    for a in (('rt', 'raw'), ('rt', 'rawx'), ('rt', 'rtl')):
        b = tuple(r for r in R if r not in a)
        r_ = sp([f(k, a) for k in keys], [f(k, b) for k in keys]); hs.append((a, b, r_))
    rm = statistics.mean(h[2] for h in hs)
    print(name, '拆半相關：', [(('+'.join(a)), ('+'.join(b)), round(r_, 3)) for a, b, r_ in hs], '→ 平均 %.3f，Spearman-Brown 校正後四渲染平均的信度 %.3f' % (rm, 2 * rm / (1 + rm)))
print('方塊題兩語序（四渲染平均後）Spearman', round(sp([statistics.mean(z(k, r, 'sqA') for r in R) for k in keys], [statistics.mean(z(k, r, 'sqB') for r in R) for k in keys]), 3))
# 四渲染、兩語序平均後的最終分數：各群名次與判是比例
tab = json.loads((J / 'feat_table.json').read_text())
fin = {k: sq(k, R) for k in keys}; fst = {k: st(k, R) for k in keys}
o = sorted(keys, key=lambda k: fin[k]); rank = {k: i / (len(o) - 1) for i, k in enumerate(o)}
print('最終方塊題分數：判是比例 %.2f；z 標準差 %.2f' % (sum(v > 0 for v in fin.values()) / len(fin), statistics.pstdev(fin.values())))
for g, h in (('rm70', '實測 0.17'), ('g84', '未量'), ('g142', '未量'), ('g43', '實測 0.68'), ('keep54', '推算約 0.8'), ('rest', '推算 0.62～0.73')):
    ks = [k for k in keys if tab[k]['grp'] == g]
    print('   %-7s %4d 名次 %.2f 判是 %.2f；只用原始彩色兩種渲染的判是 %.2f  %s' % (g, len(ks), statistics.mean(rank[k] for k in ks), sum(fin[k] > 0 for k in ks) / len(ks),
                                                               sum(sq(k, ('raw', 'rawx')) > 0 for k in ks) / len(ks), h))
print('旗標內 Spearman：最終方塊題對 2f %.3f、對舊 VLM %.3f、對孤立亮斑 B %.3f' % (sp([fin[k] for k in keys], [tab[k]['rk2f'] for k in keys]), sp([fin[k] for k in keys], [tab[k]['vlm'] for k in keys]), sp([fin[k] for k in keys], [tab[k]['B'] for k in keys])))
json.dump({'sq': fin, 'st': fst}, open(J / 'vlm_ud3_flag_z.json', 'w'))
