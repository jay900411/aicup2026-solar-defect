# 經 stdin 送到 5090（只讀）：merged_native（synth_shape 的原始合併）與 merged2gsx_native 的合成列種類組成，並比對兩邊 cells／streak／blob 的 key 是否相同。
import collections, csv, json, pathlib, re, sys
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs/synth_keep/aicup_synth'
REAL = {'G%02d' % n for n in range(1, 13)}
out = {}
keys = {}
for name in ('merged_native', 'merged2gsx_native'):
    rows = list(csv.DictReader(open(A / name / 'manifest_IR.csv', encoding='utf-8')))
    c = collections.Counter((re.sub(r'\d+', '#', r['key'].split('/')[-1]), r['label']) for r in rows if r['group'] not in REAL)
    out[name] = {f'{k}|{l}': n for (k, l), n in sorted(c.items())}
    keys[name] = {r['key'] for r in rows if r['group'] not in REAL and re.search(r'(cells|streak|blob)', r['key'])}
out['same_cells_streak_blob_keys'] = keys['merged_native'] == keys['merged2gsx_native']
out['n_keys'] = {k: len(v) for k, v in keys.items()}
print(json.dumps(out, ensure_ascii=False))
