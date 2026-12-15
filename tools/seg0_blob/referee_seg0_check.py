# 本機（12/01）：g1 標記檢查用的裁判（2f 三個全資料權重）認不認得段 0 的真熱點？
#   用現成的段 0 分數（seg0_all_ef.json 的 Fs0～Fs2），算它把段 0「熱點堆」（實測命中 ≥0.6 的群，229 個，純度約六到八成）判成熱的比例。
#   它連真的段 0 熱點都只認得一半左右 → g1 精修後「翻成不熱 45%」說明不了熱點被抹掉（精修本來就是把圖變成段 0 的樣子）；
#   認得八九成 → 翻轉才比較像真的抹掉。另報亮正常堆、從沒判熱兩堆當對照。
import json
import math
import os
import pathlib
import statistics

J = pathlib.Path(os.environ['AICUP_WORK']) / 'v20/hn_r1'
S = json.loads((J / 'seg0_all_ef.json').read_text(encoding='utf-8'))
objs = json.loads((J / 'seg0_objs.json').read_text(encoding='utf-8'))
keys = [f"{pathlib.Path(o[0]).stem}|{o[1]}" for o in objs]
v = S['Fs0']
islog = max(v) <= 0.0
print('Fs0 範圍', round(min(v), 3), round(max(v), 3), '中位', round(statistics.median(v), 3), '→', '視為 log 機率' if islog else '視為機率', '｜個數', len(v), len(keys))
P = json.loads((J / 'gan_pools.json').read_text())
groups = (('熱點堆（命中 ≥0.6 的群）', set(P['hot_tr'] + P['hot_ho'])), ('亮正常堆（命中 ≤0.35 的群）', set(P['low_tr'] + P['low_ho'])),
          ('從沒判熱', set(P['never_tr'] + P['never_ho'])))
pr = {k: statistics.fmean((math.exp(S[f'Fs{s}'][i]) if islog else S[f'Fs{s}'][i]) for s in '012') for i, k in enumerate(keys)}
for name, grp in groups:
    xs = [pr[k] for k in grp if k in pr]
    n = sum(x >= 0.5 for x in xs)
    print(f'{name}：裁判判熱 {n}/{len(xs)} = {n / len(xs):.3f}')
