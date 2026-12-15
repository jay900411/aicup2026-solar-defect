# 經 stdin 送到 5090（只讀）：合成批次的進度（batches.log 尾段、各批次資料夾有沒有 DONE、失敗旗標）。
import json, pathlib, sys
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
log = (A / 'batches.log').read_text(encoding='utf-8', errors='replace').splitlines() if (A / 'batches.log').exists() else []
print(json.dumps({'log_tail': [l[:260] for l in log[-12:]], 'done': sorted(p.parent.name for p in A.glob('batch_*/DONE')),
                  'failed': (A / 'FAILED_BATCHES').read_text(encoding='utf-8') if (A / 'FAILED_BATCHES').exists() else None,
                  'all_done': (A / 'DONE_BATCHES').exists()}, ensure_ascii=False))
