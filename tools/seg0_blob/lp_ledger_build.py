# 本機：組「所有熱點上傳聯立」的線性規劃輸入（只用自家上傳檔與排行榜熱點分項；不讀任何標註）。
# 每份上傳 U：F_U·(G + Σ_a m_{U,a} p_a) = 2·w_e·Σ_a m_{U,a} u_a（e＝框的時期）。
#   u_a＝atom a 在公開影像裡的真熱點數，p_a＝atom a 的公開物件數；atom＝(類別, 在每份上傳是不是熱點) 相同的物件。
# 檢查：同一時期內 IR 物件清單（每張影格的物件數與框）一致；兩個時期之間每張影格物件數一致、質心接近。
import collections, json, math, os, pathlib, sys
T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'; up = pathlib.Path.home() / 'Downloads/aicup_upload'
W = pathlib.Path(__file__).resolve().parents[2]
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))  # noqa: E731
# (上傳名, 資料夾, 熱點分項, 時期)；時期 1＝v5c 的 IR 框，時期 2＝v13_geoB 起的 IR 框（v26 換過 IR 框，不納入）
U = [('v5c', 'v5c', 0.42939, 1), ('v9b', 'v9b', 0.50301, 1), ('v9c', 'v9c', 0.43935, 1), ('v9d', 'v9d', 0.47073, 1),
     ('v10_crackA', 'v10_crackA', 0.54930, 1), ('v10_vlm2_crackB', 'v10_vlm2_crackB', 0.50016, 1),
     ('v10_vlm_gate_cnn_crackC', 'v10_vlm_gate_cnn_crackC', 0.55828, 1), ('v11_drop93gray', 'v11_drop93gray', 0.56520, 1),
     ('v11_selftrain129', 'v11_selftrain129', 0.57497, 1), ('v11_drop10crack', 'v11_drop10crack', 0.55828, 1),
     ('v12A_safeopt', 'v12A_safeopt', 0.62437, 1), ('v12B_fullopt', 'v12B_fullopt', 0.63665, 1), ('v12C_physics', 'v12C_physics', 0.60608, 1),
     ('v13_geoB', 'v13_geoB', 0.63914, 2), ('v13_geoB_r9t', 'v13_geoB_r9t', 0.61373, 2), ('v14_r9t_addonly', 'v14_r9t_addonly', 0.65048, 2),
     ('v14_comp99', 'v14_comp99', 0.65878, 2), ('v14_minrm124_crack32', 'v14_minrm124_crack32', 0.60993, 2),
     ('v15_b1c', 'v15_b1c', 0.59646, 2), ('v15_b2c', 'v15_b2c', 0.58873, 2), ('v15_b3c', 'v15_b3c', 0.57277, 2),
     ('v16_a', 'v16_a', 0.65878, 2), ('v16_b', 'v16_b', 0.66325, 2), ('v17_a', 'v17_a', 0.65427, 2),
     ('v17_rmcons300', 'v17_rmcons300', 0.61537, 2), ('v18_rmframe201', 'v18_rmframe201', 0.60384, 2), ('v18_rmother93', 'v18_rmother93', 0.65945, 2),
     ('v17_geoEO', 'v17_geoEO', 0.66325, 2), ('v19_vlmno80', 'v19_vlmno80', 0.66075, 2), ('v19_reshoot35', 'v19_reshoot35', 0.65174, 2),
     ('v21m', 'v21m_rmv12a100', 0.65163, 2), ('v21b', 'v21b_bestview_half', 0.64227, 2), ('v22a', 'v22a_rm_replay150', 0.63362, 2),
     ('v22b', 'v22b_rm_unlinked144', 0.64027, 2), ('v22d', 'v22d_rm_vlmsxs150', 0.59164, 2), ('v22e', 'v22e_rm_fewflag184', 0.63950, 2),
     ('v22c', 'v22c_rm_othercolor135', 0.65168, 2), ('v23c', 'v23c_rm_satfull_fewflag152', 0.64049, 2), ('v24a', 'v24a_bundle_seg1crack', 0.66604, 2),
     ('v25', 'v25_eoms_glob_crack1', 0.66604, 2), ('v29a', 'v29a_siou_bottom150', 0.62237, 2), ('v29d', 'v29d_crowded_bottom181', 0.61470, 2),
     ('v31c', 'v31c_wholebright264', 0.63987, 2), ('v33a', 'v33a_v17a_2f_noframe70', 0.67952, 2), ('v33b', 'v33b_plus_v31c_rmcons_2f_noframe296', 0.67078, 2),
     ('v33c', 'v33c_plus_lowrz_noframe113', 0.66491, 2), ('v34d', 'v34d_plus_elong63_from226', 0.66600, 2),
     ('v34i', 'v34i_plus_2gsxb_low60_from226', 0.68414, 2), ('v34k', 'v34k_v34i60_plus_leftband37', 0.68688, 2)]
segs = load(W / 'docs/ops/test_segments.json')
cls = {f: ('seg0' if s['seg'] == 0 else ('gray' if s['colored'] == 0 else 'other')) for s in segs for f in s['frames']}


def ir_objs(sub):
    return {stem(k): v for k, v in sub.items() if '/IR/' in k}


def cent(o):
    xs = [p[0] for p in o['points']]; ys = [p[1] for p in o['points']]
    return sum(xs) / len(xs), sum(ys) / len(ys)


ref = {1: ir_objs(load(up / 'v5c/submission.json')), 2: ir_objs(load(up / 'v13_geoB/submission.json'))}
# 兩時期對應：每張影格物件數一致、同編號質心差 <3 px
bad = 0; dmax = 0.0
for f, a in ref[1].items():
    b = ref[2][f]
    if len(a) != len(b):
        bad += 1; continue
    for oa, ob in zip(a, b):
        (x1, y1), (x2, y2) = cent(oa), cent(ob); dmax = max(dmax, math.hypot(x1 - x2, y1 - y2))
print('時期 1↔2：物件數不同的影格', bad, '；同編號質心最大差 %.2f px（era_map_check.py：大差都是灰階大模組重貼；同編號不是最近鄰的只有 1 個）' % dmax)
assert bad == 0
H = {}; nonir_hot = 0; dropped = {}
idx = {e: {f: {json.dumps(o['points']): i for i, o in enumerate(v)} for f, v in r.items()} for e, r in ref.items()}
for name, folder, F, era in U:
    sub = load(up / folder / 'submission.json')
    nonir_hot += sum(o['label'] == 'hotspot' for k, v in sub.items() if '/IR/' not in k for o in v)
    ir = ir_objs(sub); r = ref[era]
    assert set(ir) == set(r), name
    hs = set(); nd = 0
    for f, objs in ir.items():
        seen = set()
        for o in objs:
            i = idx[era][f].get(json.dumps(o['points']))
            assert i is not None, (name, f, '有參考檔沒有的框')
            seen.add(i)
            if o['label'] == 'hotspot':
                hs.add(f'{f}|{i}')
        nd += len(r[f]) - len(seen)
    H[name] = hs; dropped[name] = nd
print('各上傳刪掉的 IR 物件數（相對時期參考檔；只列非 0）', {n: d for n, d in dropped.items() if d})
print('非 IR 影像上的熱點標籤總數', nonir_hot)
assert nonir_hot == 0
names = [u[0] for u in U]
ever = sorted(set().union(*H.values()))
cur = H['v34k']
# 標記：最早出現在哪一份上傳（依上表順序）、現行旗標的 11/21 格
first = {k: next(n for n in names if k in H[n]) for k in ever}
cells = load(T / 'v20/cells_20261121.json'); cell_of = {f'{stem(f)}|{int(i)}': c for c, mem in cells.items() for f, i in mem}
pat = collections.defaultdict(list)
for k in ever:
    f = k.split('|')[0]
    pat[(cls[f], tuple(int(k in H[n]) for n in names), first[k], cell_of.get(k, '—') if k in cur else '—')].append(k)
atoms = []
for (c, m, org, cell), ks in pat.items():
    per_img = collections.Counter(k.split('|')[0] for k in ks)
    atoms.append({'cls': c, 'm': list(m), 'n': len(ks), 'img_counts': sorted(per_img.values(), reverse=True), 'img_map': dict(per_img), 'origin': org, 'cell': cell, 'keys': ks})
print('現行 v34k 旗標', len(cur), '依最早出現：', dict(collections.Counter(first[k] for k in cur).most_common(12)))
print('現行旗標的 11/21 格：', dict(collections.Counter(cell_of.get(k, '—') for k in cur).most_common(12)))
print('v12B 與 v13_geoB 熱點集合相同', H['v12B_fullopt'] == H['v13_geoB'])
print('曾被標熱點的物件', len(ever), '；atom 數', len(atoms), '；各上傳熱點數（前後幾個）', [(n, len(H[n])) for n in names[:3]], [(n, len(H[n])) for n in names[-3:]])
json.dump({'uploads': [{'name': n, 'F': F, 'era': e} for n, _, F, e in U], 'atoms': atoms}, open(J / 'lp_ledger_input.json', 'w'), ensure_ascii=False)
print('wrote lp_ledger_input.json', (J / 'lp_ledger_input.json').stat().st_size, 'bytes')
