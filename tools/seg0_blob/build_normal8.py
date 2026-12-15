# 本機：用 11/29 20:55 那把 8 特徵正常板子量尺（normal_realism_remote.py，舊成像 0.966），同一把尺量 v2（s61v2_real）與 v3（s61v3_real）的真實正常列。
# 只取量尺本體（到邏輯迴歸為止，不出圖）；佔位符整份替換後才送出。
import ast, json, pathlib
J = pathlib.Path(__file__).resolve().parent
W = pathlib.Path(__file__).resolve().parents[2]
s = (W / 'tools/seg0_blob/normal_realism_remote.py').read_text(encoding='utf-8')
s = s.split('# 兩區對照圖')[0]
src = (J / 'seg0_flags_arm_run_d.py').read_text(encoding='utf-8')
FLAGS = json.loads(src.split('FLAGS = json.loads(r"""')[1].split('""")')[0])
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
SEG0 = sorted({pathlib.Path(f).stem for x in segs if x['seg'] == 0 for f in x['frames']})
assert s.count('__FLAGS__') == 1 and s.count('__SEG0__') == 1
s = s.replace('__FLAGS__', json.dumps(sorted(FLAGS))).replace('__SEG0__', json.dumps(SEG0))
a = "sb = SK / 'simhe_s61b'\n"
assert s.count(a) == 1
s = s.replace(a, "sb = SK / SBDIR\n")
body = s.split("sb = SK / SBDIR\n")
pre, post = body[0], "sb = SK / SBDIR\n" + body[1]
prog = pre + "RES = {}\nfor SBDIR in ('s61v2_real', 's61v3_real'):\n    rng = random.Random(1129)\n" + '\n'.join('    ' + l for l in post.splitlines()) + "\n    RES[SBDIR] = {k: out.get(k) for k in ('logreg_auc_5fold', 'single_feature_auc', 'n_real', 'n_sim')}\nprint(json.dumps(RES, ensure_ascii=False))\n"
ast.parse(prog)
assert '<HOST_ACCOUNT>' not in prog
(J / 'normal8_run.py').write_text(prog, encoding='utf-8')
print('ok')
