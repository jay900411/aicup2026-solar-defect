# 經 wmi 背景跑在 5090（11/29 往上加量）：組臂 2x、4x 的訓練清單與切片陣列（D: runs/synth_keep/aicup_synth/merged{2x,4x}_{native,s61}）。
# 底＝2gsxb：merged2gsx_native（原路徑，--crops）與 merged2gsxb_s61（σ1.3 模糊的段 0 尺度，--sim-crops）。
# 2x＝底＋b1；4x＝底＋b1＋b2＋b3。每批＝shape（丟 pos_substring，和 2gsx 相同）＋st 成對＋sq2 成對。
# 新批次的 s61 切片照 blur_sets_remote.py 同一套模糊（通道 0：高斯 σ1.3、四捨五入、截到 9～254、原本 ≤8 的像素不動；其他通道原樣）。
# 清單加 w 欄：真實列空白；合成列（group＝EXT 且 key 以 synth 開頭）w＝64/k（熱點）或 1/k（正常），k＝2（2x）或 4（4x）。
#   train_cls 的 apply_row_weights：取樣權重＝w÷類別損失權重 → 合成熱點 8/k、合成負例 1/k；真實列不變（正常 1、熱點 8）。
#   → 四個部分（真實正常、真實熱點、合成熱點、合成負例）每輪被抽到的總量和 2gsxb 相同，只差不重複的合成實例多 k 倍。
# 陣列逐列寫出（清單一列對陣列一列，idx＝0..N−1）；主清單與 s61 清單逐列 key/obj/idx 相同。已存在就拒絕。完成寫 DONE_MERGE_SCALE（含檢查結果）。
import collections, csv, json, pathlib, re, sys, time
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
SB = 1.3
REAL = {'G%02d' % n for n in range(1, 13)}
ARMS = {'4x': (4, ['b1', 'b2', 'b3']), '2x': (2, ['b1'])}
GENS = [('shape', 'synth_native.npy', 'synth_s61.npy'), ('st', 'synth2gst_pair_native.npy', 'synth2gst_pair_s61.npy'),
        ('sq2', 'synth2gsq2_pair_native.npy', 'synth2gsq2_pair_s61.npy')]
t0 = time.time()
for arm in ARMS:
    for side in ('native', 's61'):
        if (A / f'merged{arm}_{side}').exists():
            raise SystemExit(f'exists: merged{arm}_{side}')
if not (A / 'DONE_BATCHES').exists():
    raise SystemExit('batches not done')


def rd(p):
    with open(p, encoding='utf-8') as f:
        r = csv.DictReader(f)
        return list(r), list(r.fieldnames)


def blur(c):
    g = c[0]
    x = cv2.GaussianBlur(g.astype(np.float32), (0, 0), SB)
    x = np.clip(np.rint(x), 9, 254).astype(c.dtype); x[g <= 8] = g[g <= 8]
    o = np.array(c, copy=True); o[0] = x
    return o


def is_syn(r):
    return r.get('group') == 'EXT' and r['key'].startswith('synth')


def kind(r):
    return re.sub(r'\d+', '#', r['key'].split('/')[-1])


bn_rows, fields = rd(A / 'merged2gsx_native' / 'manifest_IR.csv')
bs_rows, _ = rd(A / 'merged2gsxb_s61' / 'manifest_IR.csv')
bn = np.load(A / 'merged2gsx_native' / 'crops_IR.npy', mmap_mode='r')
bs = np.load(A / 'merged2gsxb_s61' / 'crops_IR.npy', mmap_mode='r')
NB = len(bn_rows)
assert NB == len(bs_rows) == bn.shape[0] == bs.shape[0], (NB, len(bs_rows), bn.shape, bs.shape)
assert all(a['key'] == b['key'] and a['obj'] == b['obj'] and a['idx'] == b['idx'] == str(i) for i, (a, b) in enumerate(zip(bn_rows, bs_rows))), 'base not aligned'
assert all(is_syn(r) == (r['group'] not in REAL) for r in bn_rows), 'non-real rows that are not synth'
assert 'w' not in fields


def batch_parts(tag):
    parts = []
    for gen, fn_n, fn_s in GENS:
        d = A / f'batch_{gen}_{tag}'
        assert (d / 'DONE').exists(), d.name
        rn, _ = rd(d / 'manifest_native.csv'); rs, _ = rd(d / 'manifest_s61.csv')
        an = np.load(d / fn_n, mmap_mode='r'); as_ = np.load(d / fn_s, mmap_mode='r')
        assert len(rn) == len(rs) and all(a['key'] == b['key'] and a['idx'] == b['idx'] and a['label'] == b['label'] for a, b in zip(rn, rs)), d.name
        assert [int(r['idx']) for r in rn] == list(range(len(rn))), d.name
        assert an.shape[0] >= len(rn) and as_.shape[0] >= len(rn) and an.shape[1:] == bn.shape[1:] and as_.shape[1:] == bn.shape[1:], d.name
        assert all(is_syn(r) for r in rn), d.name
        keep = [i for i, r in enumerate(rn) if not r['key'].endswith('/pos_substring')]
        parts.append((gen, tag, an, as_, keep, rn, rs))
    return parts


def mass(rows, k):
    m = collections.Counter()
    for r in rows:
        hot = r['label'] == 'hotspot'
        if is_syn(r):
            m['syn_hot' if hot else 'syn_neg'] += (8.0 / k if hot else 1.0 / k)
        else:
            neg = r['label'] == 'solar_panel'
            m['real_neg' if neg else 'real_' + r['label']] += (1.0 if neg else 8.0)
    return {a: round(b, 1) for a, b in sorted(m.items())}


info = {'base_rows': NB, 'base_mass_2gsxb': mass(bn_rows, 1)}
for arm, (k, tags) in ARMS.items():
    parts = [p for t in tags for p in batch_parts(t)]
    N = NB + sum(len(p[4]) for p in parts)
    outs = {}
    for side in ('native', 's61'):
        d = A / f'merged{arm}_{side}'; d.mkdir()
        outs[side] = np.lib.format.open_memmap(str(d / 'crops_IR.npy'), mode='w+', dtype=bn.dtype, shape=(N,) + bn.shape[1:])
    for a in range(0, NB, 4000):
        b = min(a + 4000, NB)
        outs['native'][a:b] = bn[a:b]; outs['s61'][a:b] = bs[a:b]
    wv = lambda r: repr(64.0 / k) if r['label'] == 'hotspot' else repr(1.0 / k)  # noqa: E731
    rows = {'native': [], 's61': []}
    for rn, rs in zip(bn_rows, bs_rows):
        w = wv(rn) if is_syn(rn) else ''
        rows['native'].append({**rn, 'w': w}); rows['s61'].append({**rs, 'w': w})
    off = NB; src_map = []
    for gen, tag, an, as_, keep, rn_all, rs_all in parts:
        for si in keep:
            rn, rs = rn_all[si], rs_all[si]
            outs['native'][off] = an[si]
            outs['s61'][off] = blur(np.asarray(as_[si]))
            w = wv(rn)
            rows['native'].append({**{c: rn.get(c, '') for c in fields}, 'idx': str(off), 'w': w})
            rows['s61'].append({**{c: rs.get(c, '') for c in fields}, 'idx': str(off), 'w': w})
            src_map.append((gen, tag, si)); off += 1
    assert off == N
    for side in ('native', 's61'):
        outs[side].flush()
        with open(A / f'merged{arm}_{side}' / 'manifest_IR.csv', 'w', newline='', encoding='utf-8') as f:
            wr = csv.DictWriter(f, fieldnames=fields + ['w']); wr.writeheader(); wr.writerows(rows[side])
    del outs
    # 檢查：重讀清單與陣列
    mn, _ = rd(A / f'merged{arm}_native' / 'manifest_IR.csv'); ms, _ = rd(A / f'merged{arm}_s61' / 'manifest_IR.csv')
    xn = np.load(A / f'merged{arm}_native' / 'crops_IR.npy', mmap_mode='r'); xs = np.load(A / f'merged{arm}_s61' / 'crops_IR.npy', mmap_mode='r')
    chk = {'rows': len(mn), 'shape': list(xn.shape), 'same_shape': xn.shape == xs.shape,
           'aligned': len(mn) == len(ms) == xn.shape[0] and all(a['key'] == b['key'] and a['obj'] == b['obj'] and a['idx'] == b['idx'] == str(i) for i, (a, b) in enumerate(zip(mn, ms)))}
    rng = np.random.default_rng(7)
    bi = sorted(set(rng.integers(0, NB, 20).tolist()) | {0, NB - 1})
    chk['base_rows_equal'] = all(np.array_equal(xn[i], bn[i]) and np.array_equal(xs[i], bs[i]) for i in bi)
    ni = sorted(set(rng.integers(NB, N, 20).tolist()) | {NB, N - 1})
    pmap = {(g, t): (an, as_) for g, t, an, as_, _, _, _ in parts}
    chk['new_rows_equal'] = all(np.array_equal(xn[i], pmap[src_map[i - NB][:2]][0][src_map[i - NB][2]]) and
                                np.array_equal(xs[i], blur(np.asarray(pmap[src_map[i - NB][:2]][1][src_map[i - NB][2]]))) for i in ni)
    chk['kinds'] = {f'{a}|{b}': n for (a, b), n in sorted(collections.Counter((kind(r), r['label']) for r in mn if is_syn(r)).items())}
    chk['n_syn'] = sum(is_syn(r) for r in mn); chk['n_syn_w'] = sum(r['w'] != '' for r in mn)
    chk['n_real_w_nonempty'] = sum(r['w'] != '' for r in mn if not is_syn(r))
    chk['mass'] = mass(mn, k)
    chk['blur_mean_abs_change_new'] = round(float(np.mean([np.abs(xs[i, 0].astype(np.float32) - pmap[src_map[i - NB][:2]][1][src_map[i - NB][2]][0].astype(np.float32)).mean() for i in ni])), 2)
    chk['sec'] = round(time.time() - t0)
    info[arm] = chk
    print(arm, json.dumps(chk, ensure_ascii=False), flush=True)
ok = all(info[a]['aligned'] and info[a]['same_shape'] and info[a]['base_rows_equal'] and info[a]['new_rows_equal'] and info[a]['n_real_w_nonempty'] == 0 for a in ARMS)
(A / ('DONE_MERGE_SCALE' if ok else 'FAILED_MERGE_SCALE')).write_text(json.dumps(info, ensure_ascii=False), encoding='utf-8')
print('MERGE ' + json.dumps({'ok': ok, 'sec': round(time.time() - t0)}), flush=True)
