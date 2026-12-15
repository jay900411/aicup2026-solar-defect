# 本機：組 xpos_check_run.py（經 stdin 送 5090，只讀）：段 0 沒旗標板子、全部旗標、訓練正常／熱點列（v2 成像）、全部模擬的亮點位置與強度分布。
# 目的：「最亮處在切片右緣」是熱點的特徵，還是段 0（或切片方向）每片板子都這樣。
import ast, json, pathlib
J = pathlib.Path(__file__).resolve().parent
W = pathlib.Path(__file__).resolve().parents[2]
t = (J / 'hot_profile_tmpl.py').read_text(encoding='utf-8')
head = t.split("out = {'flags': {}, 'synth': {}, 'train_hot': {}}")[0]
src = (J / 'seg0_flags_arm_run_d.py').read_text(encoding='utf-8')
FLAGS = json.loads(src.split('FLAGS = json.loads(r"""')[1].split('""")')[0])
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
seg0 = sorted({pathlib.Path(f).stem for s in segs if s['seg'] == 0 for f in s['frames']})
body = r'''
FS = set(FLAGS)
rows0 = list(csv.DictReader(open(ROOT / 'runs/submit/v5c/crops_ir/manifest_IR.csv', encoding='utf-8')))
arr0 = np.load(ROOT / 'runs/submit/v5c/crops_ir/crops_IR.npy', mmap_mode='r')
SEG0 = set(json.loads(r"""__SEG0__"""))
rng = random.Random(1129)
key = lambda r: f"{pathlib.Path(r['key']).stem}|{int(r['obj'])}"
def summ(ps):
    ps = [p for p in ps if p is not None]
    if not ps:
        return {'n': 0}
    return {a: [round(float(np.percentile([p[a] for p in ps], q)), 3) for q in (10, 25, 50, 75, 90)] for a in ps[0]} | {'n': len(ps),
            'x_ge_0.8': round(float(np.mean([p['x'] >= 0.8 for p in ps])), 3), 'x_le_0.2': round(float(np.mean([p['x'] <= 0.2 for p in ps])), 3)}
out = {}
un = [r for r in rows0 if pathlib.Path(r['key']).stem in SEG0 and key(r) not in FS]
out['counts'] = {'rows0': len(rows0), 'seg0_rows': sum(pathlib.Path(r['key']).stem in SEG0 for r in rows0), 'unflagged': len(un), 'key_example': rows0[0]['key'], 'seg0_example': sorted(SEG0)[0]}
out['seg0_unflagged'] = summ([prof(arr0[int(r['idx']), 0]) for r in rng.sample(un, min(1500, len(un)))])
out['seg0_flags'] = summ([prof(arr0[int(r['idx']), 0]) for r in rows0 if key(r) in FS])
oth = [r for r in rows0 if pathlib.Path(r['key']).stem not in SEG0]
out['other_seg_test'] = summ([prof(arr0[int(r['idx']), 0]) for r in rng.sample(oth, min(1500, len(oth)))])
d = A / 'merged2v2_s61'
rows = list(csv.DictReader(open(d / 'manifest_IR.csv', encoding='utf-8'))); arr = np.load(d / 'crops_IR.npy', mmap_mode='r')
nr = [r for r in rows if r['group'] != 'EXT' and r['label'] == 'normal' and int(r['obj']) % 2 == 0]
out['train_normal_v2'] = summ([prof(arr[int(r['idx']), 0]) for r in rng.sample(nr, min(1500, len(nr)))])
hr = [r for r in rows if r['group'] != 'EXT' and r['label'] == 'hotspot' and int(r['obj']) % 2 == 0]
out['train_hot_v2'] = summ([prof(arr[int(r['idx']), 0]) for r in hr])
ex = [r for r in rows if r['group'] == 'EXT']
out['synth_all_v2'] = summ([prof(arr[int(r['idx']), 0]) for r in rng.sample(ex, min(1500, len(ex)))])
print(json.dumps(out, ensure_ascii=False))
'''
code = head.replace('__FLAGS__', json.dumps(FLAGS)) + '\n' + body.replace('__SEG0__', json.dumps(seg0))
ast.parse(code)
(J / 'xpos_check_run.py').write_text(code, encoding='utf-8')
print('ok seg0 frames', len(seg0))
