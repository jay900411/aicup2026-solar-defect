# 本機（12/01）：精修圖分類器（2fganall）用在「補漏掉的熱點」之前的盤點——段 0 沒旗標的模組裡，它最像熱點的那些是哪種？
#   (1) 沒旗標（v39a 標正常）的段 0 模組裡，2fganall 名次最高的前 300：多少在「同一片板子別張已有旗標」的實體上（過去補這種命中 0.05～0.25）、
#       多少是同影格緊鄰旗標（≤1.3 個模組長邊，交界重複）、和 B 前 300 重疊多少、在過去補熱點群裡出現過多少（及那些群的命中）。
#   (2) 扣掉實體已有旗標與交界重複後，剩下的前 60／100 的 B 分數分布（B 很低＝和 B 不同的資訊；B 接近門檻＝B 的低分帶，過去補 0.47）。
import json
import math
import os
import pathlib
import statistics
from collections import Counter

W = pathlib.Path(__file__).resolve().parents[2]
T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'
UP = pathlib.Path.home() / 'Downloads/aicup_upload'
v39 = json.loads((UP / 'v39a_v35d_plus_v38c_seg0boxes/submission.json').read_bytes().decode('utf-8'))
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
seg0 = {pathlib.Path(f).stem for s in segs if s['seg'] == 0 for f in s['frames']}
flags = {f'{pathlib.Path(k).stem}|{j}' for k, v in v39.items() if '/IR/' in k and pathlib.Path(k).stem in seg0 for j, o in enumerate(v) if o['label'] == 'hotspot'}
G = json.loads((J / 'arm2fganall_seg0.json').read_text(encoding='utf-8')); gk = list(G)


def rank01(a):
    o = sorted(range(len(a)), key=lambda i: a[i]); r = [0.0] * len(a)
    for n, i in enumerate(o):
        r[i] = n / (len(a) - 1)
    return r


R2g = dict(zip(gk, [statistics.fmean(z) for z in zip(*[rank01([G[k][s] for k in gk]) for s in range(3)])]))
B = json.loads((J / 'b_seg0_scores.json').read_text())['scores']
objs = json.loads((J / 'seg0_objs.json').read_text(encoding='utf-8'))
pos = {f"{pathlib.Path(o[0]).stem}|{o[1]}": (o[2], o[3]) for o in objs}
cl = json.loads((T / 'v17/rankens/research_20261113/seg0_clusters_r08.json').read_text(encoding='utf-8'))['clusters']
ent = {f'{pathlib.Path(k).stem}|{int(i)}': f'e{ci}' for ci, m_ in enumerate(cl) for k, i in m_}
flag_ent = {ent[k] for k in flags if k in ent}
by_frame = {}
for k in flags:
    by_frame.setdefault(k.split('|')[0], []).append(k)


def adjacent(k):
    if k not in pos:
        return False
    x, y = pos[k]
    return any(math.hypot(pos[f][0] - x, pos[f][1] - y) <= 1.3 * 61 for f in by_frame.get(k.split('|')[0], []) if f in pos and f != k)


kind = {b['name']: (b.get('kind'), b.get('rate')) for b in json.loads((T / 'v20/bags_f0055.json').read_text(encoding='utf-8'))['bags']}
src = (W / 'tools/seg0_blob/fusion_llp.py').read_text(encoding='utf-8')
g = {'__name__': 'fl', '__file__': str(W / 'tools/seg0_blob/fusion_llp.py')}
exec(compile(src[:src.index('ALL = list(range(len(NAMES)))')], 'fusion_llp_prefix', 'exec'), g)
add_of = {}
for n, m, h in g['bags']:
    if kind.get(n, ('remove',))[0] == 'add':
        for k in m:
            add_of.setdefault(k, []).append((n, round(h, 2)))
nonflag = [k for k in R2g if k.split('|')[0] in seg0 and k not in flags]
top = sorted(nonflag, key=lambda k: -R2g[k])[:300]
topB = set(sorted(nonflag, key=lambda k: -B.get(k, -99))[:300])
print('段 0 沒旗標模組', len(nonflag), '｜2fganall 前 300：')
print('  實體已有旗標（同一片板子別張有旗標）', sum(ent.get(k) in flag_ent for k in top), '｜同影格緊鄰旗標', sum(adjacent(k) for k in top),
      '｜和 B 前 300 重疊', len(set(top) & topB), '｜在過去補熱點群裡', sum(k in add_of for k in top))
print('  過去補熱點群出現次數', Counter(n for k in top for n, h in add_of.get(k, [])).most_common(8))
clean = [k for k in top if ent.get(k) not in flag_ent and not adjacent(k)]
print('  扣掉實體已有旗標與交界重複後剩', len(clean))
for N in (60, 100):
    c = clean[:N]
    bs = sorted(B.get(k, -99) for k in c)
    print(f'  前 {N}：B 分數（log 機率）四分位 {bs[len(bs) // 4]:.2f}／{bs[len(bs) // 2]:.2f}／{bs[3 * len(bs) // 4]:.2f}；'
          f'其中 B>log(0.05) 的 {sum(b > math.log(0.05) for b in bs)} 個；曾在補熱點群 {sum(k in add_of for k in c)} 個；涵蓋 {len({ent.get(k, k) for k in c})} 片板子、{len({k.split("|")[0] for k in c})} 張影格')
json.dump({'clean_top': clean}, open(J / 'adds_pool_2fganall.json', 'w'))
