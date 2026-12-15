"""Local: build the measurement file v48a = v39a + the frozen 40 segment-0 modules (refined-arm additions) relabelled hotspot.
Only those 40 objects change (label solar_panel -> hotspot, reason = v39a's most common segment-0 hotspot sentence, same box).
Checks: exact diff, no (label, reason) combination disappears, official format check, no overwrite."""
import hashlib, json, os, pathlib, subprocess, sys
from collections import Counter
W = pathlib.Path(sys.argv[1]); T = pathlib.Path(os.environ['AICUP_WORK']); J = T/'v20/hn_r1'; UP = pathlib.Path.home()/'Downloads/aicup_upload'
sys.path.insert(0, str(W/'tools/final_chain'))
from chain_guard import load, save
v39 = load(UP/'v39a_v35d_plus_v38c_seg0boxes/submission.json', '175588b7494a20e66cf10364f2b77a5b')
fz = json.loads((J/'adds_refined_low40.json').read_text()); sel = fz['selected']; assert fz['arm'] == 'old_full_low_approved' and fz['K'] == 40 and len(set(sel)) == 40
segs = json.loads((W/'docs/ops/test_segments.json').read_text(encoding='utf-8')); seg0 = {pathlib.Path(f).stem for s in segs if s['seg'] == 0 for f in s['frames']}
img = {pathlib.Path(k).stem: k for k in v39 if '/IR/' in k}
reason = Counter(o['reason'] for k, v in v39.items() if '/IR/' in k and pathlib.Path(k).stem in seg0 for o in v if o['label'] == 'hotspot').most_common(1)[0][0]
new = {k: [dict(o) for o in v] for k, v in v39.items()}; changed = []
for key in sel:
    fr, j = key.split('|'); k = img[fr]; j = int(j); o = v39[k][j]
    assert fr in seg0 and o['label'] == 'solar_panel' and set(o) == {'label', 'points'}
    new[k][j] = {'label': 'hotspot', 'points': o['points'], 'reason': reason}; changed.append((k, j))
diff = [(k, j) for k in v39 for j, (a, b) in enumerate(zip(v39[k], new[k])) if a != b]
assert sorted(diff) == sorted(changed) and all(len(v39[k]) == len(new[k]) for k in v39)
combos = lambda d: {(o['label'], o.get('reason')) for v in d.values() for o in v}  # noqa: E731
assert combos(v39) <= combos(new)
name = 'v48a_v39a_refined_add40'; d = UP/name; d.mkdir(exist_ok=False)
h = save(d/'submission.json', json.dumps(new, ensure_ascii=False, separators=(',', ':')).encode('utf-8'), None)
kit = T/'kit'
r = subprocess.run([sys.executable, '-I', str(kit/'make_submission.py'), '--check', str(d/'submission.json'), '--test-images', str(kit/'test_images.csv')], capture_output=True, text=True)
print(json.dumps({'file': str(d/'submission.json').replace(str(pathlib.Path.home()), '~'), 'md5': h, 'changed': len(changed), 'reason_used': reason[:20] + '…',
                  'format_check': (r.stdout.strip().splitlines() or [r.stderr[-200:]])[0]}, ensure_ascii=False))
