# 經 stdin 送到 5090（只讀）：哪些臂有段 0 全模組分數檔（arm2b_*/arm2b_all_s*_seg0.json 或其他已知位置），各有幾個種子。
import json, pathlib, sys
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
out = {}
for d in sorted(A.glob('arm*')):
    fs = sorted(p.name for p in d.glob('*_seg0.json'))
    if fs:
        out[d.name] = fs
for pat in ('runs/**/arm1b*/*seg0*.json', 'runs/**/*arm1*all*seg0*.json'):
    for p in ROOT.glob(pat):
        out.setdefault('other', []).append(str(p.relative_to(ROOT)))
print(json.dumps(out, ensure_ascii=False))
