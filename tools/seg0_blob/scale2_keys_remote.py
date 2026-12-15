# 經 stdin 送到 5090（只讀）：往上加量佇列已完成的訓練鍵（scale2_steps.json）、失敗旗標、是否全部完成。
import json, pathlib, sys
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
sp = A / 'scale2_steps.json'
print(json.dumps({'keys': sorted(json.loads(sp.read_text(encoding='utf-8'))) if sp.exists() else [],
                  'failed': (A / 'FAILED_SCALE2').read_text(encoding='utf-8') if (A / 'FAILED_SCALE2').exists() else None,
                  'done': (A / 'DONE_SCALE2').exists()}))
