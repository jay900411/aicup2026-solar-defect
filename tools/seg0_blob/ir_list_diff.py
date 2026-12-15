# 本機：時期 2 各份上傳的 IR 物件清單和 v13_geoB 比——物件數不同的影格數、框不同的物件數；物件數不同時，看是多了還是少了、在哪些航段。
import collections, json, pathlib
up = pathlib.Path.home() / 'Downloads/aicup_upload'; W = pathlib.Path(__file__).resolve().parents[2]
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
ld = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))  # noqa: E731
segs = ld(W / 'docs/ops/test_segments.json'); seg_of = {f: s['seg'] for s in segs for f in s['frames']}
ref = {stem(k): v for k, v in ld(up / 'v13_geoB/submission.json').items() if '/IR/' in k}
F = ['v13_geoB_r9t', 'v14_comp99', 'v16_b', 'v17_geoEO', 'v19_vlmno80', 'v19_reshoot35', 'v21m_rmv12a100', 'v21b_bestview_half', 'v22a_rm_replay150',
     'v22c_rm_othercolor135', 'v23c_rm_satfull_fewflag152', 'v24a_bundle_seg1crack', 'v25_eoms_glob_crack1', 'v29a_siou_bottom150', 'v31c_wholebright264',
     'v33a_v17a_2f_noframe70', 'v34k_v34i60_plus_leftband37']
prev = None
for n in F:
    ir = {stem(k): v for k, v in ld(up / n / 'submission.json').items() if '/IR/' in k}
    ncnt = [f for f in ref if len(ir[f]) != len(ref[f])]
    nbox = sum(1 for f in ref if len(ir[f]) == len(ref[f]) for a, b in zip(ir[f], ref[f]) if a['points'] != b['points'])
    d = collections.Counter(len(ir[f]) - len(ref[f]) for f in ncnt)
    print('%-34s 物件數不同的影格 %3d（差值分布 %s；航段 %s）；同數影格裡框不同的物件 %d' % (n, len(ncnt), dict(d.most_common(4)), dict(collections.Counter(seg_of.get(f) for f in ncnt).most_common(4)), nbox))
