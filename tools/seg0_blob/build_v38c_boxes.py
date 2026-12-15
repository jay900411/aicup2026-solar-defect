# 本機：v38c——只在段 0 的 IR 影像換成 v38 的框（偏差校正的雙偵測器平均）；
# 其他偽彩色與灰階維持現行框。段 0 在關卡上兩項都比現行好（蓋到黑區 −0.00006、漏蓋非黑區 −0.00133），其他兩種成像沒過。EO、標籤、成因句不動。
import json, pathlib, sys
up = pathlib.Path(__import__('os').environ.get('AICUP_UPLOAD') or pathlib.Path.home() / 'Downloads/aicup_upload')
W = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(W / 'tools/final_chain'))
from chain_guard import load, save  # noqa: E402  （12/01 加：輸入核 MD5、輸出不覆寫不同內容）
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
seg = {stem(f): s['seg'] for s in segs for f in s['frames']}
cur = load(up / 'v35c_v34k_plus_rest103/submission.json', '4008aa2c306fcfdff4864c75b313e7c1')
v38 = load(up / 'v38_v35c_irens_biascorr/submission.json', '8721d29d7d8ffd1f53f419a141b645bf')
out = {}; n = 0
for k in cur:
    if '/IR/' in k and seg.get(stem(k)) == 0:
        out[k] = v38[k]; n += sum(a['points'] != b['points'] for a, b in zip(cur[k], v38[k]))
    else:
        out[k] = cur[k]
assert all([o['label'] for o in out[k]] == [o['label'] for o in cur[k]] for k in cur)
d = up / 'v38c_v35c_irens_seg0only'; d.mkdir(exist_ok=True)
b = json.dumps(out, ensure_ascii=False, separators=(',', ':')).encode('utf-8'); h = save(d / 'submission.json', b, 'e1984887c30a6460353c9a98767a356f')
print('段 0 換框', n, 'MD5', h)
