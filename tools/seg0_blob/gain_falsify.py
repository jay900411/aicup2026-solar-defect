# 本機：「標註者依實際溫差判斷 → 拉伸大的影格裡的亮點較少被標」的否證（只用已實測的對照）。
# frame_gain.json＝11/25 frame_stretch.py 的每張影格相對增益（對數；大＝拉伸大＝實際溫差範圍小）。
import json, os, pathlib, statistics
T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'
G = json.loads((T / 'v20/frame_gain.json').read_text())
print(type(G), (list(G.keys())[:5] if isinstance(G, dict) else len(G)))
g = G.get('g', G) if isinstance(G, dict) else G
if isinstance(g, dict):
    k0 = next(iter(g)); print('樣本', k0, g[k0])
fr = lambda k: k.split('|')[0]  # noqa: E731
gv = {f: (v if isinstance(v, (int, float)) else v[0]) for f, v in g.items()} if isinstance(g, dict) else {}
frames = sorted(gv); o = sorted(frames, key=lambda f: gv[f]); rk = {f: i / (len(o) - 1) for i, f in enumerate(o)}
L = lambda f, k: set(json.loads((J / f).read_text(encoding='utf-8'))[k])  # noqa: E731
rm70, keep54 = L('v33a_sets.json', 'remove'), L('v33a_sets.json', 'keep')
K = json.loads((J / 'v34k_sets.json').read_text()); i60 = set(json.loads((J / 'v34i_list.json').read_text()))
g226 = L('v33b_sets.json', 'remove'); d63 = set(json.loads((J / 'v34d_list.json').read_text())); o103 = g226 - d63 - i60; g43 = L('v33c_sets.json', 'remove')
D = json.loads((T / 'v20/bags_f0055.json').read_text(encoding='utf-8'))['bags']
key = lambda x: f"{pathlib.Path(x.split('|')[0] if isinstance(x, str) else x[0]).stem}|{int(x.split('|')[1] if isinstance(x, str) else x[1])}"  # noqa: E731
groups = [('v33a 拔的 70', rm70, 0.17), ('v34i 60', i60, 0.29), ('左緣 37', set(K['left37']), 0.30), ('另外 103', o103, 0.35), ('43 個', g43, 0.68), ('留下 54', keep54, 0.80), ('右緣 26', set(K['right26']), 0.90)]
for b in D:
    if b.get('rate') is not None and b['name'] in ('v15_b1c', 'v15_b3c', 'v10_vlm_gate_cnn_crackC', 'v12B_fullopt', 'v18_rmframe201', 'v14_comp99', 'v29a', 'v23c'):
        groups.append((b['name'], {key(x) for x in (b.get('remove') or []) + (b.get('add') or [])}, float(b['rate'])))
print('各已實測群所在影格的拉伸名次（0＝拉伸最小、1＝最大）與命中：')
pts = []
for name, s, h in groups:
    v = [rk[fr(k)] for k in s if fr(k) in rk]
    if not v:
        continue
    pts.append((statistics.mean(v), h))
    print('  %-26s 命中 %.2f  有值 %3d／%3d  名次平均 %.2f  上三分之一的比例 %.2f' % (name, h, len(v), len(s), statistics.mean(v), sum(x >= 2 / 3 for x in v) / len(v)))


def sp(a, b):
    def r(v):
        o2 = sorted(range(len(v)), key=lambda i: v[i]); out = [0.0] * len(v)
        for j, i in enumerate(o2):
            out[i] = j
        return out
    ra, rb = r(a), r(b); ma, mb = statistics.mean(ra), statistics.mean(rb)
    return sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5


print('群層級 Spearman（拉伸名次平均 對 命中）：%.2f（假說預測為負）' % sp([p[0] for p in pts], [p[1] for p in pts]))
