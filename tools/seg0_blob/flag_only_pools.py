# 本機（12/01）：兩邊都是旗標的段 0 對照——第二階段 c1～c7 用的「熱點堆對正常堆」，正常堆八成五不是旗標，
#   教的其實是「像不像被判熱」（≈B）。真正在旗標內有分量的只有「拿掉型」量測群：
#   低＝拿掉後實測命中低的舊旗標（拿掉型、命中 ≤0.36），高＝拿掉後實測命中高、又放回去的旗標（拿掉型、命中 ≥0.6）。
#   (1) 列出兩邊各有哪些群、多少個；(2) B、2f、2fganall（g1 精修圖重訓）、群訓練分類器（只報，它用過其中幾群訓練）在這對上的 AUC，
#   全體與「一半群對另一半群」；(3) 完美預測器在這對上的上限（用各邊平均命中算）。
#   另：(4) 44a 那 60 個依所屬量測群拆開，已量群的預期命中扣掉後，沒量過那幾個隱含的命中。
import json
import math
import os
import pathlib
import statistics

W = pathlib.Path(__file__).resolve().parents[2]
T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'
src = (W / 'tools/seg0_blob/fusion_llp.py').read_text(encoding='utf-8')
g = {'__name__': 'fl', '__file__': str(W / 'tools/seg0_blob/fusion_llp.py')}
exec(compile(src[:src.index('ALL = list(range(len(NAMES)))')], 'fusion_llp_prefix', 'exec'), g)
bags, Bsc = g['bags'], g['B']
kind = {b['name']: b.get('kind') for b in json.loads((T / 'v20/bags_f0055.json').read_text(encoding='utf-8'))['bags']}
UP = pathlib.Path.home() / 'Downloads/aicup_upload'
v39 = json.loads((UP / 'v39a_v35d_plus_v38c_seg0boxes/submission.json').read_bytes().decode('utf-8'))
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
seg0 = {pathlib.Path(f).stem for s in segs if s['seg'] == 0 for f in s['frames']}
cur = {f'{pathlib.Path(k).stem}|{j}' for k, v in v39.items() if '/IR/' in k and pathlib.Path(k).stem in seg0 for j, o in enumerate(v) if o['label'] == 'hotspot'}
print('拿掉型以外的群（不用）：', sorted({n for n, m, h in bags if kind.get(n, 'remove') != 'remove'})[:20])
low_b = [(n, set(m), h) for n, m, h in bags if kind.get(n, 'remove') == 'remove' and h <= 0.36]
high_b = [(n, set(m), h) for n, m, h in bags if kind.get(n, 'remove') == 'remove' and h >= 0.6]
LOW = set().union(*(m for n, m, h in low_b)); HIGH = set().union(*(m for n, m, h in high_b))
amb = LOW & HIGH; LOW -= amb; HIGH -= amb
print('低（拿掉型、命中 ≤0.36）：', [(n, len(m), round(h, 2)) for n, m, h in low_b], '→', len(LOW), '個；其中現在仍是旗標', len(LOW & cur))
print('高（拿掉型、命中 ≥0.6）：', [(n, len(m), round(h, 2)) for n, m, h in high_b], '→', len(HIGH), '個；其中現在是旗標', len(HIGH & cur), '｜兩邊都有、排除', len(amb))
pl = statistics.fmean(h for n, m, h in low_b); ph = statistics.fmean(h for n, m, h in high_b)
ceil = ph * (1 - pl) + 0.5 * (ph * pl + (1 - ph) * (1 - pl))
print(f'平均命中 低 {pl:.2f}、高 {ph:.2f} → 完美預測器上限約 {ceil:.3f}（超過就是和挑選者一致）')
S = json.loads((J / 'seg0_all_ef.json').read_text(encoding='utf-8'))
objs = json.loads((J / 'seg0_objs.json').read_text(encoding='utf-8'))
okeys = [f"{pathlib.Path(o[0]).stem}|{o[1]}" for o in objs]


def rank01(a):
    o = sorted(range(len(a)), key=lambda i: a[i]); r = [0.0] * len(a)
    for n, i in enumerate(o):
        r[i] = n / (len(a) - 1)
    return r


R2f = dict(zip(okeys, [statistics.fmean(z) for z in zip(*[rank01(S[f'Fs{s}']) for s in '012'])]))
Gs = json.loads((J / 'arm2fganall_seg0.json').read_text(encoding='utf-8')); gk = list(Gs)
R2g = dict(zip(gk, [statistics.fmean(z) for z in zip(*[rank01([Gs[k][s] for k in gk]) for s in range(3)])]))
D = json.loads((J / 'poolcnn_scores.json').read_text())
PC = {k: statistics.fmean(v) for k, v in zip(D['keys'], D['scores'])}


def auc(pos, neg):
    w = sum((x > y) + 0.5 * (x == y) for x in pos for y in neg)
    return w / (len(pos) * len(neg))


SC = {'B（現行）': Bsc, '2f': R2f, '2fganall（g1 精修圖）': R2g, '群訓練分類器（用過其中幾群，只報）': PC}
hn = sorted(n for n, m, h in high_b); ln = sorted(n for n, m, h in low_b)
HA = set().union(*(m for n, m, h in high_b if n in hn[0::2])) - amb; HB = set().union(*(m for n, m, h in high_b if n in hn[1::2])) - amb
LA = set().union(*(m for n, m, h in low_b if n in ln[0::2])) - amb; LB = set().union(*(m for n, m, h in low_b if n in ln[1::2])) - amb
print('一半群：高 A', hn[0::2], '高 B', hn[1::2], '｜低 A', ln[0::2], '低 B', ln[1::2])
for name, sc in SC.items():
    a_all = auc([sc[k] for k in HIGH if k in sc], [sc[k] for k in LOW if k in sc])
    aA = auc([sc[k] for k in HA if k in sc], [sc[k] for k in LA if k in sc])
    aB = auc([sc[k] for k in HB if k in sc], [sc[k] for k in LB if k in sc])
    print(f'{name}：高對低 全體 {a_all:.3f}｜A 半 {aA:.3f}｜B 半 {aB:.3f}')
# (4) 44a 的 60 個拆開
sel = json.loads((J / 'v44a_selected.json').read_text())['selected']
rate = {}
for n, m, h in bags:
    if kind.get(n, 'remove') == 'remove':
        for k in m:
            rate.setdefault(k, []).append((n, h))
known = {k: rate[k][-1] for k in sel if k in rate}
hi_n = sum(1 for k, (n, h) in known.items() if h >= 0.6)
exp_known = sum(h for n, h in known.values())
rest = [k for k in sel if k not in known]
for hobs in (0.519, 0.541):
    imp = (60 * hobs - exp_known) / max(len(rest), 1)
    print(f'44a：h＝{hobs}；60 個裡在拿掉型量測群的 {len(known)} 個（其中命中 ≥0.6 的群 {hi_n} 個），預期命中合計 {exp_known:.1f}；'
          f'沒量過的 {len(rest)} 個隱含命中 {imp:.2f}')
