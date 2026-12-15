# 經 stdin 送到 5090（只讀）：往上加量佇列的進度——scale2.log 尾段、失敗旗標、最新一個訓練紀錄的開頭與最後兩行、已完成的步數紀錄。
import json, pathlib, sys
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
log = (A / 'scale2.log').read_text(encoding='utf-8', errors='replace').splitlines() if (A / 'scale2.log').exists() else []
out = {'log_tail': [l[:300] for l in log[-6:]], 'failed': (A / 'FAILED_SCALE2').read_text(encoding='utf-8') if (A / 'FAILED_SCALE2').exists() else None,
       'done': (A / 'DONE_SCALE2').exists()}
logs = sorted([p for d in ('arm2b_4x', 'arm2b_2gsxbc') for p in (A / d).glob('*.train.log')], key=lambda p: p.stat().st_mtime)
if logs:
    L = logs[-1].read_text(encoding='utf-8', errors='replace').splitlines()
    out['latest'] = {'file': logs[-1].parent.name + '/' + logs[-1].name, 'head': [l[:200] for l in L[:3]], 'tail': [l[:160] for l in L[-2:]]}
sp = A / 'scale2_steps.json'
out['n_done'] = len(json.loads(sp.read_text(encoding='utf-8'))) if sp.exists() else 0
print(json.dumps(out, ensure_ascii=False))
