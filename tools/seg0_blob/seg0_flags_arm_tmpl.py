# 經 stdin 送到 5090（只讀）：指定臂的全航次三個種子，對段 0 全部 v25 旗標的熱點 log 機率；另回傳沒旗標模組裡各種子分數的分位數（看整體偏移）。
# 用法：python - <臂名，例如 2gsx>
import json, pathlib, sys, tempfile
import numpy as np
A = pathlib.Path(tempfile.gettempdir()) / 'aicup_synth'
FLAGS = json.loads(r"""__FLAG__"""); SEG0 = set(json.loads(r"""__SEG0__"""))
arm = sys.argv[1]; out = {'arm': arm, 'seeds': {}, 'unflagged_q': {}}
fs = set(FLAGS)
for s in '012':
    f = A / f'arm2b_{arm}' / f'arm2b_all_s{s}_seg0.json'
    if not f.exists():
        continue
    d = json.loads(f.read_text(encoding='utf-8'))
    m = {f"{pathlib.Path(k).stem}|{int(e['obj'])}": float(e['lp_cls'][1]) for k, lst in d.items() if pathlib.Path(k).stem in SEG0 for e in lst}
    out['seeds'][s] = [round(m[k], 5) for k in FLAGS]
    u = np.array([v for k, v in m.items() if k not in fs])
    out['unflagged_q'][s] = {'n': int(len(u)), 'p50': round(float(np.median(u)), 3), 'p99': round(float(np.percentile(u, 99)), 3), 'ge_log0.5': int((u >= np.log(0.5)).sum())}
    fl = np.array(out['seeds'][s]); out['unflagged_q'][s]['flag_ge_log0.5'] = int((fl >= np.log(0.5)).sum())
print(json.dumps(out))
