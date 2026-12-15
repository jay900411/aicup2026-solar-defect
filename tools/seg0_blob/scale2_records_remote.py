# 經 stdin 送到 5090（只讀）：往上加量這輪的紀錄檔（各訓練的列數與步數、開跑前檢查、合併檢查）原樣回傳，存進 repo 當紀錄。
import json, pathlib, sys
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
out = {}
for n in ('scale2_steps.json', 'scale2_preflight.json', 'DONE_MERGE_SCALE'):
    p = A / n
    out[n] = json.loads(p.read_text(encoding='utf-8')) if p.exists() else None
print(json.dumps(out, ensure_ascii=False))
