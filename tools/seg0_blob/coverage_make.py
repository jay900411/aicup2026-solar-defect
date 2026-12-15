# 本機：把 v35c 的所有框（EO＋IR、不分標籤）壓縮後嵌進遠端程式 coverage_remote.py。
# 遠端程式比對「影像的非黑區」和「我們的框」：沒被框蓋到、大小像一片模組的區塊＝漏框候選；大半在黑區的框＝多框候選。
import base64, json, os, pathlib, zlib
up = pathlib.Path.home() / 'Downloads/aicup_upload'; J = pathlib.Path(os.environ['AICUP_WORK']) / 'v20/hn_r1'
W = pathlib.Path(__file__).resolve().parents[2]
sub = json.loads((up / 'v35c_v34k_plus_rest103/submission.json').read_text(encoding='utf-8'))
boxes = {k: [[round(c, 1) for p in o['points'] for c in p] for o in v] for k, v in sub.items()}
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
cls = {pathlib.Path(f).stem: ('seg0' if s['seg'] == 0 else ('gray' if s['colored'] == 0 else 'other')) for s in segs for f in s['frames']}
blob = base64.b64encode(zlib.compress(json.dumps({'boxes': boxes, 'cls': cls}).encode('utf-8'), 9)).decode()
src = (J / 'coverage_remote_tmpl.py').read_text(encoding='utf-8')
assert src.count('__BLOB__') == 1
(J / 'coverage_remote.py').write_text(src.replace('__BLOB__', blob), encoding='utf-8')
print('images', len(boxes), 'objects', sum(len(v) for v in boxes.values()), 'blob', len(blob))
