"""唯讀：段 3 裡 baseline 標的、新偵測器標的、兩者都標的裂縫，各在哪些影格、哪個模組編號（看是不是同一片模組在連續影格反覆出現）。"""
import collections, json, os, pathlib, sys
ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
J = load(ROOT/'runs/research_20261110/joint_mc3_test_scores.json')
det_eo = load(ROOT/'runs/submit/v5c/det_eo_base.json')['pred']
base_eo = load(ROOT/'runs/submit/v5c/pdet_eo_base.json')
seg_of = {}
for sg in load(ROOT/'runs/explore/test_segments.json'):
    for fr in sg['frames']:
        seg_of[fr] = str(sg['seg']) if sg['seg'] < 8 else 'other'
D = {(k, i) for k in det_eo for i, v in enumerate(J['scores']['argmax'][k]) if v >= 0.25}
B = {(k, int(r['obj'])) for k, rows in base_eo.items() if k in det_eo for r in rows if r['p_det'] == 1.0}
s3 = {k for k in det_eo if seg_of.get(pathlib.Path(k).stem) == '3'}
out = {}
for name, s in (('both', D & B), ('det_only', D - B), ('base_only', B - D)):
    rows = sorted((pathlib.Path(k).stem, i) for k, i in s if k in s3)
    out[name] = {'n': len(rows), 'obj_counts': dict(collections.Counter(i for _, i in rows)), 'frames': [f'{f}:{i}' for f, i in rows]}
out['seg3_frames_total'] = len(s3)
out['seg3_frames_with_any_mark'] = len({k for k, _ in (D | B) if k in s3})
print(json.dumps(out, ensure_ascii=False, indent=1))
