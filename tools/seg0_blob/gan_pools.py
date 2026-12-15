# 本機（12/01）：第二階段（分類別精修）的兩堆段 0 真實素材——12/01 定的目標：熱點要像真熱點，不是熱點的也要像被歸成正常的那部分。
#   熱點堆：公開實測命中 ≥0.6 的群的段 0 成員（多半被標熱點）。
#   正常堆：(a) 從沒被任何版本判熱、也不在任何量過的群裡的段 0 模組（絕大多數是正常）；
#           (b) 實測命中 ≤0.35 的群的段 0 成員（亮、被我們判過熱，但多半沒被標）。
# 重用 fusion_llp.py 的 36 群（鍵＝v5c 編號＝切片清單的「影格|obj」）。輸出 $AICUP_WORK/v20/hn_r1/gan_pools.json。
import json
import os
import pathlib

W = pathlib.Path(__file__).resolve().parents[2]
src = (W / 'tools/seg0_blob/fusion_llp.py').read_text(encoding='utf-8')
g = {'__name__': 'fl', '__file__': str(W / 'tools/seg0_blob/fusion_llp.py')}
exec(compile(src[:src.index('ALL = list(range(len(NAMES)))')], 'fusion_llp_prefix', 'exec'), g)
KEYS, bags = g['KEYS'], g['bags']
J = pathlib.Path(os.environ['AICUP_WORK']) / 'v20/hn_r1'
ft = json.loads((J / 'feat_table.json').read_text())  # v25 段 0 的 1,052 個旗標
hot, low, member = {}, {}, set()
for n, mem, h in bags:
    member |= set(mem)
    if h >= 0.6:
        for k in mem:
            hot.setdefault(k, []).append((n, h))
    elif h <= 0.35:
        for k in mem:
            low.setdefault(k, []).append((n, h))
both = set(hot) & set(low)
hot_k = sorted(set(hot) - both); low_k = sorted(set(low) - both)
never = sorted(k for k in KEYS if k not in member and k not in ft)
print('熱點堆（命中 ≥0.6 的群）', len(hot_k), '｜正常堆 b（命中 ≤0.35 的群）', len(low_k), '｜兩邊都有、排除', len(both), '｜正常堆 a（從沒判熱、沒量過）', len(never))
print('熱點堆來源', sorted({n for k in hot_k for n, h in hot[k]}))
print('正常堆 b 來源', sorted({n for k in low_k for n, h in low[k]}))
# 依「同一片板子」（實體群集 seg0_clusters_r08；沒在群集裡的自成一片）分 80／20：判別器只看 80%，20% 留給評估，
# 免得同一片板子的不同照片同時出現在訓練與評估兩邊。
import random  # noqa: E402
cl = json.loads((pathlib.Path(os.environ['AICUP_WORK']) / 'v17/rankens/research_20261113/seg0_clusters_r08.json').read_text(encoding='utf-8'))['clusters']
ent = {}
for ci, mem in enumerate(cl):
    for k, i in mem:
        ent[f'{pathlib.Path(k).stem}|{int(i)}'] = f'e{ci}'
allk = sorted(set(hot_k) | set(low_k) | set(never))
ents = sorted({ent.get(k, k) for k in allk})
rnd = random.Random(20261201); rnd.shuffle(ents)
hold_e = set(ents[:len(ents) // 5])
out = {}
for name, ks in (('hot', hot_k), ('low', low_k), ('never', never)):
    out[name + '_tr'] = [k for k in ks if ent.get(k, k) not in hold_e]
    out[name + '_ho'] = [k for k in ks if ent.get(k, k) in hold_e]
print({k: len(v) for k, v in out.items()})
json.dump(out, open(J / 'gan_pools.json', 'w'))
