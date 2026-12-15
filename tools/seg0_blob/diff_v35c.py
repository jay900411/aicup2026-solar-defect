# 本機：v35c 和 v34k 逐物件比——只允許名單上 103 個熱點改成正常（標籤與成因句），框、其他物件、影像清單都不變。
import json, os, pathlib
up = pathlib.Path(__import__('os').environ.get('AICUP_UPLOAD') or pathlib.Path.home() / 'Downloads/aicup_upload'); J = pathlib.Path(os.environ['AICUP_WORK']) / 'v20/hn_r1'
W = pathlib.Path(__file__).resolve().parents[2]
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
a = json.loads((up / 'v34k_v34i60_plus_leftband37/submission.json').read_text(encoding='utf-8'))
b = json.loads((up / 'v35c_v34k_plus_rest103/submission.json').read_text(encoding='utf-8'))
want = set(json.loads((J / 'v35c_list.json').read_text())) - set(json.loads((W / 'docs/ops/v34k_list_20261128.json').read_text(encoding='utf-8')))
assert set(a) == set(b)
changed, other = set(), 0
for k in a:
    assert len(a[k]) == len(b[k]), k
    for i, (x, y) in enumerate(zip(a[k], b[k])):
        if x == y:
            continue
        if x['points'] != y['points']:
            other += 1; continue
        if '/IR/' in k and x['label'] == 'hotspot' and y['label'] == 'solar_panel':
            changed.add(f'{stem(k)}|{i}')
        else:
            other += 1
print('熱點→正常', len(changed), '；和名單相符', changed == want, '；其他差異', other)
assert changed == want and other == 0
