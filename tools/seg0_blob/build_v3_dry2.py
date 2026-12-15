# 本機：v3 校準試產第二輪——第一輪發現倍數加大，小亮點在段 0 尺度幾乎不變亮（圓團 57→64、細長 59→60），只有大長條到 90；
# 懷疑新版成像的「色度降到 1/4」把小亮點的顏色沖淡、反查回灰階就不亮。這輪：色度 1/2、不降（1）× 倍數 1.0、2.0，同樣量每型亮點。
# 只換成像裡那一行（chroma_down_bgr(col, 4) → (col, C)），其餘同第一輪。輸出到 v3dry2_*，不碰第一輪與 v2 的資料夾。
import ast, base64, importlib.util, json, pathlib
J = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('b3', J / 'build_v3_dry.py'); b3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b3)
SET = [('c2m10', 2, 1.0), ('c2m20', 2, 2.0), ('c1m10', 1, 1.0), ('c1m20', 1, 2.0)]
progs = {}
for tag, c, m in SET:
    amp = {k: m for k in b3.KINDS}
    for g, size in (('shape2b', 80), ('st', 300), ('sq2', 300)):
        s = b3.v3(g, amp, f'v3dry2_{g}_{tag}', size)
        s = b3.one(s, 'col = chroma_down_bgr(col, 4)\n', f'col = chroma_down_bgr(col, {c})\n', 'chroma')
        ast.parse(s); progs[f'{g}_{tag}'] = s
drv = (J / 'v3dry_run.py').read_text(encoding='utf-8')
head, rest = drv.split('PROGS = json.loads(base64.b64decode(r"""', 1)
rest = rest.split('""").decode', 1)[1]
drv = head + 'PROGS = json.loads(base64.b64decode(r"""' + base64.b64encode(json.dumps(progs).encode('utf-8')).decode() + '""").decode' + rest
TAGS = [t for t, _, _ in SET]
drv = drv.replace("if (A / ('v3dry_' + d)).exists():\n        raise SystemExit('exists: v3dry_' + d)", "if (A / ('v3dry2_' + d)).exists():\n        raise SystemExit('exists: v3dry2_' + d)")
drv = drv.replace("for mt in ('m10', 'm18', 'm28'):\n    ps = []", 'for mt in ' + repr(tuple(TAGS)) + ':\n    ps = []')
drv = drv.replace("p = A / f'_v3dry_{n}.py'", "p = A / f'_v3dry2_{n}.py'")
drv = drv.replace("    for mt in ('m10', 'm18', 'm28'):\n        d = A / f'v3dry_{g}_{mt}'", '    for mt in ' + repr(tuple(TAGS)) + ":\n        d = A / f'v3dry2_{g}_{mt}'")
assert drv.count('v3dry2_') == 4 and repr(tuple(TAGS)) in drv, drv.count('v3dry2_')
ast.parse(drv)
assert '<HOST_ACCOUNT>' not in drv
(J / 'v3dry2_run.py').write_text(drv, encoding='utf-8')
print('ok', len(progs))
