# 本機：修 build_v3_full.py 的錯——REALISM 字串的 .replace 只套到最後一段字面字串，前半段的 __FLAGS__／__SEG0__ 沒換到，遠端讀旗標時 JSON 解析失敗（只影響像不像紀錄，不影響訓練）。
import ast, json, pathlib
J = pathlib.Path(__file__).resolve().parent
s = (J / '_v3_realism.py').read_text(encoding='utf-8')
src = (J / 'seg0_flags_arm_run_d.py').read_text(encoding='utf-8')
FLAGS = json.loads(src.split('FLAGS = json.loads(r"""')[1].split('""")')[0])
segs = json.loads((pathlib.Path(__file__).resolve().parents[2] / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
SEG0 = sorted({pathlib.Path(f).stem for x in segs if x['seg'] == 0 for f in x['frames']})
assert s.count('__FLAGS__') == 1 and s.count('__SEG0__') == 1
s = s.replace('__FLAGS__', json.dumps(sorted(FLAGS))).replace('__SEG0__', json.dumps(SEG0))
ast.parse(s)
(J / 'v3_realism_fixed.py').write_text(s, encoding='utf-8')
print('ok')
