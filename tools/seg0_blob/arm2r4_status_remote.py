# 經 stdin 送到 5090（只讀）：臂 2gsx 的進度；可帶參數「等待秒數」（最多 540），等到 DONE／FAILED 或時間到就回來。
import json, pathlib, sys, tempfile, time
A = pathlib.Path(sys.executable).parents[2] / 'runs' / 'synth_keep' / 'aicup_synth'; OUT = A / 'arm2b_2r4'
wait = min(int(sys.argv[1]), 540) if len(sys.argv) > 1 else 0
t0 = time.time()
while time.time() - t0 < wait and not (OUT / 'DONE_ARM2B').exists() and not (OUT / 'FAILED_ARM2B').exists():
    time.sleep(10)
done = sorted(p.name for p in OUT.glob('arm2b_*_s61b.json')) + sorted(p.name for p in OUT.glob('arm2b_all_*_seg0.json'))
tail = ''
lf = A / 'arm2r4.log'
if lf.exists():
    b = lf.read_bytes()
    for enc in ('utf-8', 'utf-16', 'cp950'):
        try:
            tail = b.decode(enc); break
        except Exception:
            continue
    tail = ' | '.join(x.strip() for x in tail.replace('\r', '\n').split('\n') if x.strip())[-400:]
print(json.dumps({'DONE': (OUT / 'DONE_ARM2B').exists(), 'FAILED': ((OUT / 'FAILED_ARM2B').read_text(encoding='utf-8') if (OUT / 'FAILED_ARM2B').exists() else None),
                  'scored': done, 'waited': round(time.time() - t0), 'log_tail': tail}, ensure_ascii=False))
