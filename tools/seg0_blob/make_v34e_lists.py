# 本機：v34e 的名單（11/28，定義在看任何上傳結果前寫定）。
#   條件：現行旗標（v33a 沒拔的）、沒方框（暗環 <8 且 2f 名次 <0.8）、孤立亮斑 B < 23.63（段 0 沒旗標模組 3,000 個的第 90 百分位）、
#         不是細長型（78 號圖同一把尺，細長度 <3；保護長條型）。
#   v34e＝上述條件裡落在 v33b 那 226 個（實測 0.39）的；v34e_rest＝落在其他群的（只列出、不組檔）。
import json, pathlib, collections
J = pathlib.Path(__file__).resolve().parent
tab = json.loads((J / 'feat_table.json').read_text())
THR = 23.63
cand = sorted(k for k, t in tab.items() if t['grp'] != 'rm70' and not t['framed'] and t['B'] < THR)
el = [k for k in cand if tab[k]['elong'] >= 3]
keep = [k for k in cand if tab[k]['elong'] < 3]
print('沒方框且 B<23.63 的現行旗標', len(cand), '；其中細長（排除）', len(el), '；剩', len(keep))
print('  依群：', dict(collections.Counter(tab[k]['grp'] for k in keep)), '；被排除的細長依群：', dict(collections.Counter(tab[k]['grp'] for k in el)))
e226 = [k for k in keep if tab[k]['grp'] in ('g84', 'g142')]; erest = [k for k in keep if tab[k]['grp'] not in ('g84', 'g142')]
g84 = set(json.loads((J / 'v34a_sets.json').read_text(encoding='utf-8'))['remove']); v34c = set(json.loads((J / 'v34c_list.json').read_text()))
print('v34e（在 226 裡）', len(e226), '個，影格', len({k.split('|')[0] for k in e226}), '；和 v34a 的 84 重疊', len(set(e226) & g84), '、和 v34c 的 57 重疊', len(set(e226) & v34c))
print('  c05：', sum(tab[k]['c05'] for k in e226), '；舊 VLM<0.5：', sum(tab[k]['vlm'] < 0.5 for k in e226), '；亮斑位置：', dict(collections.Counter(tab[k]['zone'] for k in e226)))
print('v34e_rest', len(erest), '個：', dict(collections.Counter(tab[k]['grp'] for k in erest)), '；c05：', sum(tab[k]['c05'] for k in erest))
el226 = [k for k in el if tab[k]['grp'] in ('g84', 'g142')]
json.dump(e226, open(J / 'v34e_list.json', 'w'))
json.dump({'v34e': e226, 'rest': erest, 'excluded_elong_226': el226, 'excluded_elong_all': el}, open(J / 'v34e_sets.json', 'w'))
