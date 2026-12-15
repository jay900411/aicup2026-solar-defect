# 本機：灰階 58 還原（v35d）對 v35c——文字斷崖的覆蓋：各自有幾個灰階航段（以及灰階大航段）至少有一個 IR 熱點預測。
import collections, json, pathlib
W = pathlib.Path(__file__).resolve().parents[2]
up = pathlib.Path.home() / 'Downloads/aicup_upload'
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
info = {s['seg']: s for s in segs}
seg_of = {stem(f): s['seg'] for s in segs for f in s['frames']}
gray = {s['seg'] for s in segs if s['colored'] == 0}
big = {s['seg'] for s in segs if s['colored'] == 0 and len(s['frames']) >= 10}
print('灰階航段', len(gray), '其中 ≥10 張的大航段', len(big), '；灰階影格', sum(len(info[g]['frames']) for g in gray))
for name in ('v35c_v34k_plus_rest103', 'v35d_v35c_restore_gray58'):
    d = json.loads((up / name / 'submission.json').read_bytes().decode('utf-8'))
    hs = collections.Counter(seg_of.get(stem(k)) for k, v in d.items() if '/IR/' in k for o in v if o['label'] == 'hotspot')
    g = {s for s in hs if s in gray}
    print(name, '灰階熱點', sum(hs[s] for s in g), '個；有熱點的灰階航段', len(g), '／', len(gray), '；大航段', len(g & big), '／', len(big))
