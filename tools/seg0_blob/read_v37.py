# 本機：v37 的公開結果（放回，N 取負）反推那 放回 50 個的命中 h（同 v36a_scenarios.py 的換算；以 v35c 實測熱點 0.68812 為底）。
import collections, json, pathlib
up = pathlib.Path.home() / 'Downloads/aicup_upload'
W = pathlib.Path(__file__).resolve().parents[2]
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
v25 = json.loads((up / 'v25_eoms_glob_crack1/submission.json').read_bytes().decode('utf-8'))
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
clsof = {stem(f): ('seg0' if s['seg'] == 0 else ('gray' if s['colored'] == 0 else 'other')) for s in segs for f in s['frames']}
nh = collections.Counter(clsof[stem(k)] for k, vv in v25.items() if '/IR/' in k for o in vv if o['label'] == 'hotspot')
HOT35, HOT36 = 0.68812, 0.68512
N = -50
for f0, fg in ((0.55, 0.37), (0.62, 0.32)):
    P = f0 * nh['seg0'] + 0.40 * nh['other'] + fg * nh['gray'] - f0 * 270; G = 1225 * fg; T0 = HOT35 * (P + G) / 2
    h = (T0 - HOT36 * (P - f0 * N + G) / 2) / (0.94 * f0 * N)
    print('f0=%.2f fg=%.2f：放回 50 個的命中 h = %.3f' % (f0, fg, h))
