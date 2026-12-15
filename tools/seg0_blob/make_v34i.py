# 本機：v34i 的名單與 100 號圖（11/28）。
#   母體：v33b 那 226 個（實測 0.39）裡細長度 <3 的（163 個；細長的留給 v34d 量）。
#   v34i＝母體裡臂 2gsxb（模擬加校準模糊；三種子旗標內名次平均）排最低的 60 個。對照區＝同一母體裡排最高的 30 個。
import ast, json, pathlib, collections, statistics
J = pathlib.Path(__file__).resolve().parent
tab = json.loads((J / 'feat_table.json').read_text()); m = json.loads((J / 'arm2gsxb_flag_rank.json').read_text())
R = json.loads((J / 'locex_out.json').read_text()); q90 = R['unflagged_q']['90']
pop = sorted((k for k in tab if tab[k]['grp'] in ('g84', 'g142') and tab[k]['elong'] < 3), key=lambda k: m[k])
low, high = pop[:60], pop[-30:][::-1]
d = set(json.loads((J / 'v34d_list.json').read_text())); assert not (set(low) & d)
print('母體', len(pop), '；最低 60：g84', sum(tab[k]['grp'] == 'g84' for k in low), 'g142', sum(tab[k]['grp'] == 'g142' for k in low), '；影格', len({k.split('|')[0] for k in low}),
      '；名次範圍 %.2f～%.2f' % (m[low[0]], m[low[-1]]), '；c05', sum(tab[k]['c05'] for k in low), '；舊 VLM<0.5', sum(tab[k]['vlm'] < 0.5 for k in low),
      '；局部亮度超出量低於沒旗標 p90 的', sum(R['flags'][k][0] < q90 for k in low), '；R 中位 %.1f（母體 %.1f）' % (statistics.median(R['flags'][k][0] for k in low), statistics.median(R['flags'][k][0] for k in pop)))
print('最高 30：名次範圍 %.2f～%.2f；R 中位 %.1f' % (m[high[-1]], m[high[0]], statistics.median(R['flags'][k][0] for k in high)))
z = json.loads((J / 'vlm_ud3_flag_z.json').read_text())['sq']
print('VLM 方塊題（四渲染平均）判是：最低 60 個裡', sum(z[k] > 0 for k in low), '、最高 30 個裡', sum(z[k] > 0 for k in high), '；2f 名次中位：最低 60 %.2f、最高 30 %.2f' % (statistics.median(tab[k]['rk2f'] for k in low), statistics.median(tab[k]['rk2f'] for k in high)))
json.dump(sorted(low), open(J / 'v34i_list.json', 'w')); json.dump({'low60': low, 'high30': high, 'pop': pop}, open(J / 'v34i_sets.json', 'w'))
P = {'mode': 'keys', 'rank': {k: m[k] for k in low + high},
     'sections': [['上區：v34i 要改成正常的 60 個（全部）——整片亮那兩群（226 個）扣掉細長型後，臂 2gsxb 排最不像熱點的', low],
                  ['下區（對照，不動）：同一群裡臂 2gsxb 排最像熱點的 30 個', high]]}
t = (J / 'user_sheet_tmpl.py').read_text(encoding='utf-8').replace('__P__', json.dumps(P, ensure_ascii=False)); ast.parse(t)
(J / 'user_sheet_100_remote.py').write_text(t, encoding='utf-8')
