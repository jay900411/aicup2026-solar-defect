# 本機：v36b（v2 最低 60 個，case b）的預測；改自 v36a 的預測——以 v35c 實測（熱點 0.68812、正常 0.94302、裂縫 0.92636）為底，只讓新拿掉的 80 個依命中 h 變動。
# 換算同 build_v34x.py 的 hot_f1：P＝f0×段0熱點數＋0.40×其他偽彩色＋fg×灰階、G＝1225×fg；兩套（f0 0.55／fg 0.37、f0 0.62／fg 0.32）。
# v35c 的 P＝v25 的 P − f0×270（v33a 70＋v35c 200，全在段 0）；T0 由 v35c 實測熱點反推。
import collections, json, os, pathlib, hashlib
T = pathlib.Path(os.environ['AICUP_WORK']); up = pathlib.Path.home() / 'Downloads/aicup_upload'
W = pathlib.Path(__file__).resolve().parents[2]
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
b25 = (up / 'v25_eoms_glob_crack1/submission.json').read_bytes(); assert hashlib.md5(b25).hexdigest() == '300658af95cf1bae189b9925c3625e5e'
v25 = json.loads(b25.decode('utf-8'))
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
clsof = {stem(f): ('seg0' if s['seg'] == 0 else ('gray' if s['colored'] == 0 else 'other')) for s in segs for f in s['frames']}
nh = collections.Counter(clsof[stem(k)] for k, vv in v25.items() if '/IR/' in k for o in vv if o['label'] == 'hotspot')
HOT35, NORMAL, CRACK = 0.68812, 0.94302, 0.92636
total = lambda hot: 0.3 + 0.7 * (NORMAL + hot + CRACK) / 3  # noqa: E731
print('v25 熱點', dict(nh), '；v35c 實測總分重算', round(total(HOT35), 7))
N = -50  # v37：放回 50 個（N 取負）
out = {}
for f0, fg in ((0.55, 0.37), (0.62, 0.32)):
    P = f0 * nh['seg0'] + 0.40 * nh['other'] + fg * nh['gray'] - f0 * 270; G = 1225 * fg; T0 = HOT35 * (P + G) / 2
    row = {}
    for h in (0.20, 0.30, 0.355, 0.366, 0.45, 0.53, 0.60, 0.70):
        F = 2 * (T0 - 0.94 * h * f0 * N) / (P - f0 * N + G)
        row[f'h={h}'] = round(total(F), 5)
    out[f'f0={f0}'] = row
    # 損益平衡：F 不變時的 h
    hb = (T0 - HOT35 * (P - f0 * N + G) / 2) / (0.94 * f0 * N)
    out[f'f0={f0}']['breakeven_h'] = round(hb, 3)
print(json.dumps(out, ensure_ascii=False, indent=1))
