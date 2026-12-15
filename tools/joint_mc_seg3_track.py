# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行（先跑過 joint_mc_test_scores.py 與 joint_mc_variants.py）。
# 檢查「段 3 編號 19 是同一片模組」：編號只是每張影格內的偵測順序，所以改比模組中心位置。
# 取各模型判過的編號 19 的中心中位數當參考位置；段 3 每張影格找最靠近參考位置的模組，記下距離（以模組邊長為單位）、它的編號、以及各模型有沒有判它。
# 只用測試影像推論與我們自己的預測，不讀任何標註。
import collections, json, os, pathlib, statistics, sys

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
det_eo = load(ROOT/'runs/submit/v5c/det_eo_base.json')['pred']
J = load(ROOT/'runs/research_20261110/joint_mc3_test_scores.json')['scores']['argmax']
V = load(ROOT/'runs/research_20261110/joint_mc3_variants.json')['scores']['EO_1600']['IoU>=0.5']
base = {(k, int(r['obj'])) for k, rows in load(ROOT/'runs/submit/v5c/pdet_eo_base.json').items() if k in det_eo for r in rows if r['p_det'] == 1.0}
seg3 = next(sg for sg in load(ROOT/'runs/explore/test_segments.json') if sg['seg'] == 3)
key_of = {pathlib.Path(k).stem: k for k in det_eo}


def cent(pts):
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def side(pts):
    d = lambda a, b: ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
    return (d(pts[0], pts[1]) * d(pts[1], pts[2])) ** 0.5


def flag(k, i):
    return ''.join(c for c, on in (('B', (k, i) in base), ('d', J[k][i] >= 0.25), ('D', V[k][i] >= 0.25)) if on) or '-'


frames = [f for f in seg3['frames'] if f in key_of]
c19 = [cent(det_eo[key_of[f]][19]['points']) for f in frames if len(det_eo[key_of[f]]) > 19 and flag(key_of[f], 19) != '-']
ref = (statistics.median(c[0] for c in c19), statistics.median(c[1] for c in c19))
rows, summary = [], collections.Counter()
for f in frames:
    k = key_of[f]; mods = det_eo[k]
    if not mods:
        rows.append(f'{f} n=0'); summary['no modules'] += 1; continue
    ds = [((cent(m['points'])[0] - ref[0]) ** 2 + (cent(m['points'])[1] - ref[1]) ** 2) ** 0.5 for m in mods]
    j = min(range(len(mods)), key=ds.__getitem__); u = ds[j] / side(mods[j]['points'])
    fl = flag(k, j)
    rows.append(f'{f} n={len(mods)} nearest=obj{j} dist={u:.2f}side flags={fl}')
    near = u < 0.5
    summary[f'near(<0.5 side)={near}|index19={j == 19}|flagged={fl != "-"}'] += 1
print(json.dumps({'seg3_frames_with_EO': len(frames), 'ref_centroid': [round(ref[0], 1), round(ref[1], 1)],
                  'obj19_flagged_frames_used_for_ref': len(c19),
                  'obj19_flagged_centroid_spread_px': [round(max(c[0] for c in c19) - min(c[0] for c in c19), 1),
                                                       round(max(c[1] for c in c19) - min(c[1] for c in c19), 1)],
                  'summary': dict(sorted(summary.items())), 'rows': rows}, ensure_ascii=False, indent=1))
