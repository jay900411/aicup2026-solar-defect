# 本機（12/01）：沒量過的現行段 0 旗標（不在任何拿掉型量測群）落在哪些格子——找「命中沒量過、而且可能跨過損益平衡」的整群。
#   格子與格子命中（CR）來自 v36a_null.py（11/21 的格子表；K、B、k=1 三格的 0.50 是假設，不是實測）。
import json
import os
import pathlib
import sys
from collections import Counter

W = pathlib.Path(__file__).resolve().parents[2]
T = pathlib.Path(os.environ['AICUP_WORK'])
sys.path.insert(0, str(W / 'tools/seg0_blob'))
import v36a_null  # noqa: E402
src = (W / 'tools/seg0_blob/flag_only_pools.py').read_text(encoding='utf-8')
g = {'__name__': 'fop', '__file__': str(W / 'tools/seg0_blob/flag_only_pools.py')}
exec(compile(src[:src.index("S = json.loads((J / 'seg0_all_ef.json')")], 'flag_only_prefix', 'exec'), g)
cur, bags, kind = g['cur'], g['bags'], g['kind']
measured = set().union(*(set(m) for n, m, h in bags if kind.get(n, 'remove') == 'remove'))
pool = sorted(k for k in cur if k not in measured)
c = Counter(v36a_null.cell_of.get(k, '（不在格子表）') for k in pool)
print('沒量過的現行旗標', len(pool))
for cell, n in c.most_common():
    print(f'  {cell}：{n} 個（假設命中 {v36a_null.CR.get(cell, "—")}）')
c2 = Counter(v36a_null.cell_of.get(k, '（不在格子表）') for k in cur)
print('全部現行旗標的格子分布：', dict(c2.most_common()))
json.dump({cell: [k for k in pool if v36a_null.cell_of.get(k, '（不在格子表）') == cell] for cell in c}, open(T / 'v20/hn_r1/unmeasured_by_cell.json', 'w'), ensure_ascii=False)
