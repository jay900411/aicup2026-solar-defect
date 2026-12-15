# 本機：組 v3 校準試產（經 stdin 送 5090，跑完印 JSON）。
# v3＝v2 的三支合成（2b-i 圓團／細長／方格、st 長條、sq2 方塊），只把「段 0 尺度那份」的亮點強度乘上每型倍數（原解析度那份不變、亂數不變）。
# 試產：每支各三種倍數（1.0／1.8／2.8，全部型一起乘），小批；量每型段 0 尺度切片的亮點特徵，並和 v2 的同列比對：
#   倍數 1.0 時段 0 那份應和 v2 幾乎一樣（只差浮點捨入）；任何倍數下原解析度那份都要和 v2 逐位元相同（合併靠它對回）。
import ast, base64, json, pathlib
J = pathlib.Path(__file__).resolve().parent
SRC = {g: (J / f'_v2_{g}.py').read_text(encoding='utf-8') for g in ('shape2b', 'st', 'sq2')}
LUTL = "lut = IronbowLUT.load(str(ROOT / 'data/derived/ironbow_lut.json'), fast=True); lut.mode = 'nearest'\n"


def one(s, a, b, tag):
    assert s.count(a) == 1, (tag, s.count(a))
    return s.replace(a, b)


def v3(gen, ampk, outname, size):
    s = SRC[gen]
    i = s.index(LUTL) + len(LUTL)
    s = s[:i] + 'AMPK = ' + json.dumps(ampk) + '\n' + s[i:]
    if gen == 'shape2b':
        s = one(s, "OUT = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / 'v2tmp_shape2b'\n", f"OUT = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / '{outname}'\n", 'out')
        s = one(s, 'while fi < 1500:\n', f'while fi < {size}:\n', 'loop')
        s = one(s, "    g0 = cv2.imread(str(tr / 'IR' / 'image' / pathlib.Path(k).name), cv2.IMREAD_GRAYSCALE).astype(np.float32)\n"
                   "    for j, kind in zip(pick, kinds):\n        g0 = add_pattern(g0, box(objs[j]), kind, rng)\n"
                   "    G = g0.astype(np.uint8); quads, sx, sy, G61 = render(G, objs)\n",
                "    g0 = cv2.imread(str(tr / 'IR' / 'image' / pathlib.Path(k).name), cv2.IMREAD_GRAYSCALE).astype(np.float32); _gs = g0.copy()\n"
                "    for j, kind in zip(pick, kinds):\n        _gp = g0; g0 = add_pattern(g0, box(objs[j]), kind, rng); _gs = _gs + AMPK.get(kind, 1.0) * (g0 - _gp)\n"
                "    G = g0.astype(np.uint8); quads, sx, sy, G61 = render(np.clip(_gs, 0, 255).astype(np.uint8), objs)  # v3：段 0 那份的亮點乘倍數\n", 'mix')
    else:
        s = one(s, f"    OUT = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / 'v2tmp_{gen}'; OUT.mkdir(parents=True, exist_ok=True)\n",
                f"    OUT = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / '{outname}'; OUT.mkdir(parents=True, exist_ok=True)\n", 'out')
        s = one(s, '    NP = 1500 * 2\n', f'    NP = {size}\n', 'np')
        s = one(s, "    G = np.clip(g0 + warp_layer(Lp, quads[jp], g0.shape) + warp_layer(Ln, quads[jn], g0.shape), 0, 255).astype(np.uint8)\n"
                   "    sx, sy, G61 = render(G, quads)\n",
                "    _wp = warp_layer(Lp, quads[jp], g0.shape); _wn = warp_layer(Ln, quads[jn], g0.shape)\n"
                "    G = np.clip(g0 + _wp + _wn, 0, 255).astype(np.uint8)\n"
                "    sx, sy, G61 = render(np.clip(g0 + AMPK.get('pos_' + VARIANT, 1.0) * _wp + AMPK.get('neg_' + VARIANT, 1.0) * _wn, 0, 255).astype(np.uint8), quads)  # v3\n", 'mix')
    ast.parse(s)
    assert '<HOST_ACCOUNT>' not in s
    return s


KINDS = ['pos_substring', 'pos_cells', 'neg_blob', 'neg_streak', 'pos_st', 'neg_st', 'pos_sq2', 'neg_sq2']
if __name__ == '__main__':
    progs = {}
    for mt, m in (('m10', 1.0), ('m18', 1.8), ('m28', 2.8)):
        amp = {k: m for k in KINDS}
        progs[f'shape2b_{mt}'] = v3('shape2b', amp, f'v3dry_shape2b_{mt}', 80)
        progs[f'st_{mt}'] = v3('st', amp, f'v3dry_st_{mt}', 300)
        progs[f'sq2_{mt}'] = v3('sq2', amp, f'v3dry_sq2_{mt}', 300)
    t = (J / 'hot_profile_tmpl.py').read_text(encoding='utf-8')
    prof_src = 'def prof(c):' + t.split('def prof(c):')[1].split("out = {'flags'")[0]
    drv = r'''# 經 stdin 送 5090：v3 校準試產（9 支小批，三支一組並行），跑完量段 0 尺度切片的亮點特徵、和 v2 同列比對。只寫 v3dry_* 資料夾。
import base64, csv, json, pathlib, subprocess, sys, time
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
PROGS = json.loads(base64.b64decode(r"""__PROGS__""").decode('utf-8'))
for d in PROGS:
    if (A / ('v3dry_' + d)).exists():
        raise SystemExit('exists: v3dry_' + d)
t0 = time.time(); rc = {}
for mt in ('m10', 'm18', 'm28'):
    ps = []
    for g in ('shape2b', 'st', 'sq2'):
        n = f'{g}_{mt}'; p = A / f'_v3dry_{n}.py'; p.write_text(PROGS[n], encoding='utf-8')
        ps.append((n, subprocess.Popen([sys.executable, '-B', '-X', 'utf8', str(p)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)))
    for n, pr in ps:
        out = pr.communicate()[0].decode('utf-8', 'replace').strip().splitlines()
        rc[n] = (pr.returncode, out[-1][:200] if out else '')
''' + prof_src + r'''
ARR = {'shape2b': 'synth2b_base', 'st': 'synth2gst_pair', 'sq2': 'synth2gsq2_pair'}
res = {'rc': rc, 'sec': round(time.time() - t0), 'kinds': {}, 'check': {}}
for g in ('shape2b', 'st', 'sq2'):
    v2n = np.load(A / f'v2tmp_{g}' / f'{ARR[g]}_native.npy', mmap_mode='r'); v2s = np.load(A / f'v2tmp_{g}' / f'{ARR[g]}_s61.npy', mmap_mode='r')
    for mt in ('m10', 'm18', 'm28'):
        d = A / f'v3dry_{g}_{mt}'
        if not (d / 'manifest_s61.csv').exists():
            res['check'][f'{g}_{mt}'] = 'missing'; continue
        rows = list(csv.DictReader(open(d / 'manifest_s61.csv', encoding='utf-8'))); n = len(rows)
        nat = np.load(d / f'{ARR[g]}_native.npy', mmap_mode='r'); s61 = np.load(d / f'{ARR[g]}_s61.npy', mmap_mode='r')
        same_nat = bool(np.array_equal(np.asarray(nat[:n]), np.asarray(v2n[:n])))
        dif = np.abs(np.asarray(s61[:n]).astype(np.int16) - np.asarray(v2s[:n]).astype(np.int16))
        res['check'][f'{g}_{mt}'] = {'n': n, 'native_identical_to_v2': same_nat, 's61_frac_px_diff': round(float((dif > 0).mean()), 5), 's61_max_diff': int(dif.max())}
        byk = {}
        for r in rows:
            byk.setdefault(r['key'].split('/')[-1], []).append(int(r['idx']))
        for kd, ids in byk.items():
            ps = [prof(s61[i, 0]) for i in ids]; ps = [p for p in ps if p is not None]
            if ps:
                res['kinds'][f'{kd}|{mt}'] = {a: [round(float(np.percentile([p[a] for p in ps], q)), 2) for q in (25, 50, 75)] for a in ('peak', 'area', 'x', 'edge', 'p50', 'tex', 'ring')} | {'n': len(ps)}
print(json.dumps(res, ensure_ascii=False))
'''
    drv = drv.replace('__PROGS__', base64.b64encode(json.dumps(progs).encode('utf-8')).decode())
    ast.parse(drv)
    assert '<HOST_ACCOUNT>' not in drv
    (J / 'v3dry_run.py').write_text(drv, encoding='utf-8')
    print('ok', len(progs), 'programs; driver bytes', len(drv))
