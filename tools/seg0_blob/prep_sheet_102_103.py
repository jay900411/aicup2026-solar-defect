# 本機：組 102／103 號圖的參數（真實那區的旗標用固定種子從實測過的群抽），寫出 user_sheet_102_remote.py。
#   102 熱點：上區真實＝右緣直立亮帶 26 個裡抽 6（推算約九成是官方熱點）＋D 群（v22d 整批改正常、實測約 82% 是官方熱點）仍在 v35c 的旗標裡抽 6；
#             下區模擬＝方塊型、方格型、長條型各 6。
#   103 不是熱點但長得像：上區真實＝v33a 拔掉的 70 個裡抽 12（實測約 17% 是官方熱點）；下區模擬＝圓團 3＋細長反光 3、短橢圓 3＋只有冷框或原板 3。
import ast, json, os, pathlib, random
J = pathlib.Path(os.environ['AICUP_WORK']) / 'v20/hn_r1'; D = J.parent
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
rng = random.Random(1129)
cells = json.loads((D / 'cells_20261121.json').read_text(encoding='utf-8'))
dcell = {f'{stem(f)}|{int(i)}' for f, i in cells['D VLM 並排最不明顯']}
L = json.loads((J / 'lp_ledger_input.json').read_text(encoding='utf-8')); ix = {u['name']: i for i, u in enumerate(L['uploads'])}
m = lambda a, n: a['m'][ix[n]] == 1  # noqa: E731
v35c = {k for a in L['atoms'] if m(a, 'v34k') and not (not m(a, 'v33b') and m(a, 'v34d') and m(a, 'v34i')) for k in a['keys']}
assert len(v35c) == 931, len(v35c)
right26 = sorted(json.loads((J / 'v34k_sets.json').read_text())['right26'])
d_keep = sorted((dcell & v35c) - set(right26))  # 11/29（時間見之後的提交）：去掉和右緣 26 重複的（test_404|81 兩群都有）
rm70 = sorted(json.loads((J / 'v33a_sets.json').read_text())['remove'])
print('右緣 26：', len(right26), '；D 群仍在 v35c：', len(d_keep), '；v33a 拔掉的 70：', len(rm70))
REAL_BG, SIM_BG = [120, 60, 20], [30, 90, 30]
P = {'seed': 1129, 'sheets': [
    {'name': '102', 'sections': [
        {'title': '上區（真實）：段 0 測試影像，上傳實測「大多是官方熱點」的旗標（模型實際看到的灰階）', 'bg': REAL_BG, 'rows': [
            {'label': '右緣直立亮帶那群（26 個裡隨機 6 個；推算約九成是官方熱點）', 'keys': rng.sample(right26, 6)},
            {'label': '11/21 整批改成正常、結果扣分的那群（隨機 6 個；實測約 82% 是官方熱點）', 'keys': rng.sample(d_keep, 6)}]},
        {'title': '下區（模擬）：這次訓練用的模擬熱點（畫在真實照片上，再縮到段 0 大小、加模糊）', 'bg': SIM_BG, 'rows': [
            {'label': '方塊型：亮心＋框內亮點暗點＋1～3 側較冷的細框；85% 畫在整片調亮的板子上（隨機 6 個）', 'kinds': [['pos_sq#', 6]]},
            {'label': '方格型：一到三格亮起來（隨機 6 個）', 'kinds': [['pos_cells', 6]]},
            {'label': '長條型：沿長邊的亮帶（隨機 6 個）', 'kinds': [['pos_st', 6]]}]}]},
    {'name': '103', 'sections': [
        {'title': '上區（真實）：段 0 測試影像，上傳實測「大多不是官方熱點」的旗標（模型實際看到的灰階）', 'bg': REAL_BG, 'rows': [
            {'label': '11/27 拔掉後加分的那 70 個（隨機 6 個；實測只有約 17% 是官方熱點）', 'keys': rng.sample(rm70, 12)[:6]},
            {'label': '同上那 70 個（另外隨機 6 個）', 'keys': None}]},
        {'title': '下區（模擬）：這次訓練用的模擬「不是熱點」（教模型這些長相不算熱點）', 'bg': SIM_BG, 'rows': [
            {'label': '左 3：圓團亮點（像反光）；右 3：方向隨機的細長反光', 'kinds': [['neg_blob', 3], ['neg_streak', 3]]},
            {'label': '左 3：短橢圓亮斑（長條的反例）；右 3：方塊的反例（沒冷框的亮方塊、只有冷框、原板，各三分之一）', 'kinds': [['neg_st', 3], ['neg_sq#', 3]]}]}]}]}
r12 = rng.sample(rm70, 12)
P['sheets'][1]['sections'][0]['rows'][0]['keys'] = r12[:6]; P['sheets'][1]['sections'][0]['rows'][1]['keys'] = r12[6:]
t = (J / 'user_sheet_sim_tmpl.py').read_text(encoding='utf-8')
assert t.count('__P__') == 1
t = t.replace('__P__', json.dumps(P, ensure_ascii=False)); ast.parse(t)
(J / 'user_sheet_102_remote.py').write_text(t, encoding='utf-8')
json.dump(P, open(J / 'sheet_102_103_params.json', 'w'), ensure_ascii=False)
print('ok')
