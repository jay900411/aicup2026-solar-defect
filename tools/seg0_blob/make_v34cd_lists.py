# 本機：v34c／v34d 的名單（11/28）。細長＝78 號圖同一個函式的細長度 ≥3（不捨入；flag_elong.json 存到小數 3 位，邊界值另查）。
#   v34c＝v34a 的 84 個扣掉細長的；v34d＝v33b 那 226 個裡細長的（84 裡的＋其餘 142 裡的）。
import json, pathlib
J = pathlib.Path(__file__).resolve().parent
E = json.loads((J / 'flag_elong.json').read_text())
L = lambda f, k: set(json.loads((J / f).read_text(encoding='utf-8'))[k])  # noqa: E731
g226, g84 = L('v33b_sets.json', 'remove'), L('v34a_sets.json', 'remove')
assert g84 <= g226 and len(g84) == 84 and len(g226) == 226
edge = sorted(k for k in E if 2.99 <= E[k][0] <= 3.01)
print('細長度落在 2.99～3.01 的旗標（邊界）：', [(k, E[k][0], '在 226' if k in g226 else '') for k in edge])
el = {k for k in E if E[k][0] >= 3}
c = sorted(g84 - el); d = sorted(g226 & el); d84 = sorted(g84 & el); d142 = sorted((g226 - g84) & el)
print('v34c', len(c), '個（84 扣掉細長', len(d84), '）；v34d', len(d), '個（84 裡', len(d84), '＋其餘 142 裡', len(d142), '）')
print('v34c 影格數', len({k.split('|')[0] for k in c}), '；v34d 影格數', len({k.split('|')[0] for k in d}))
json.dump(c, open(J / 'v34c_list.json', 'w')); json.dump(d, open(J / 'v34d_list.json', 'w'))
json.dump({'v34c': c, 'v34d': d, 'd84': d84, 'd142': d142}, open(J / 'v34cd_sets.json', 'w'))
