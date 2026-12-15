# 經 stdin 送到 5090（只讀）：臂 2fgan 三個全資料種子對段 0 的熱點 log 機率（lp_cls[1]），只取段 0 影格，印成 {影格|obj: [s0, s1, s2]}。
# 段 0 影格清單從 code_releases/hardneg-fb291de/seg0_frames.json 讀（產生器部署時寫入）。
import json, pathlib, sys
ROOT = pathlib.Path(sys.executable).parents[2]
VAR = '__VAR__' if not '__VAR__'.startswith('__') else '2fgan'  # 本機用 sed 換成臂名（12/01 第二版 2fganall）
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / f'arm2b_{VAR}'
SEG0 = set(json.loads((ROOT / 'code_releases' / 'hardneg-fb291de' / 'seg0_frames.json').read_text(encoding='utf-8')))
out = {}
for s in '012':
    d = json.loads((A / f'arm2b_all_s{s}_seg0.json').read_text(encoding='utf-8'))
    for k, lst in d.items():
        st = pathlib.Path(k).stem
        if st not in SEG0:
            continue
        for e in lst:
            out.setdefault(f'{st}|{int(e["obj"])}', []).append(float(e['lp_cls'][1]))
assert all(len(v) == 3 for v in out.values())
print(json.dumps(out))
