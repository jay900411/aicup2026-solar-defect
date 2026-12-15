# 本機：產生 gan_sheet_samples_remote 的可執行版（替換 CFG 與 v39a 段 0 熱點旗標清單），印出路徑。用法：python gan_sheet_fetch.py <設定名> <輸出 .py>
import json
import pathlib
import sys

W = pathlib.Path(__file__).resolve().parents[2]
UP = pathlib.Path.home() / 'Downloads/aicup_upload'
cfg, out = sys.argv[1], pathlib.Path(sys.argv[2])
v39 = json.loads((UP / 'v39a_v35d_plus_v38c_seg0boxes/submission.json').read_bytes().decode('utf-8'))
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
seg0 = {pathlib.Path(f).stem for s in segs if s['seg'] == 0 for f in s['frames']}
flags = sorted(f'{pathlib.Path(k).stem}|{j}' for k, v in v39.items() if '/IR/' in k and pathlib.Path(k).stem in seg0 for j, o in enumerate(v) if o['label'] == 'hotspot')
assert len(flags) == 782
src = (W / 'tools/seg0_blob/gan_sheet_samples_remote.py').read_text(encoding='utf-8')
src = src.replace("CFG = '__CFG__'", f"CFG = {cfg!r}").replace('r"""__FLAGS__"""', 'r"""' + json.dumps(flags) + '"""')
assert '__CFG__' not in src and '__FLAGS__' not in src
out.write_text(src, encoding='utf-8')
print(out, len(flags))
