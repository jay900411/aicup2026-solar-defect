# 經 stdin 送到 5090（只讀）：臂 2gsxb 與 2f 的訓練紀錄裡 train_cls 印的 [cls] 設定行（類別權重、抽樣、訓練列數）。
import pathlib, sys, json
ROOT = pathlib.Path(sys.executable).parents[2]
S = ROOT / 'runs/synth_keep/aicup_synth'
out = {}
for arm in ('arm2b_2gsxb', 'arm2b_2f'):
    d = S / arm
    logs = sorted(d.rglob('*.log')) + sorted(d.rglob('*.txt'))
    lines = []
    for lg in logs[:6]:
        for ln in lg.read_text(encoding='utf-8', errors='replace').splitlines():
            if ln.startswith('[cls]') or 'anomaly' in ln or 'train=' in ln:
                lines.append(lg.name + ': ' + ln[:200])
    out[arm] = {'logs': [x.name for x in logs[:10]], 'cls_lines': lines[:16]}
print(json.dumps(out, ensure_ascii=False))
