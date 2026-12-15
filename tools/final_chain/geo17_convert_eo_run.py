KEY = 'ens2flip/hyb'; MODS = ('EO',); SRC = 'runs/geometry_v17b'
# 經 stdin 送到 5090：把 runs/geometry_v17 的某一組候選，轉成 compose_geometry.py 吃的 {'old', 'new'} 格式。
# old＝orig/hyb（已驗證和 v13 的 new、也就是 v16_b 現行框逐框相同）；new＝選定的那一組。前面加一行：KEY = 'tta/full'; MODS = ('IR', 'EO')
import json, pathlib, sys
ROOT = pathlib.Path(sys.executable).parents[2]
KEY = globals()['KEY']; MODS = globals().get('MODS', ('IR', 'EO'))
src = ROOT/globals().get('SRC', 'runs/geometry_v17'); tag = KEY.replace('/', '_')
for mod in MODS:
    out = src/f'compose_{tag}_{mod}.json'
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    d = json.loads((src/f'{mod}.json').read_text(encoding='utf-8'))
    res = {k: {'old': v['orig/hyb'], 'new': v[KEY]} for k, v in d.items()}
    out.write_text(json.dumps(res), encoding='utf-8')
    print(mod, len(res), out.name, out.stat().st_size)
