# 經 stdin 送到 5090（只讀）：裂縫（EO）和熱點（IR）是不是同一片板子——只用訓練集官方標註，不看影像。
#   成對影格裡各自用影像寬高把框中心正規化到 0～1；用「只有 1 個裂縫、1 個熱點」的影格擬合 EO→IR 的線性對應（x、y 各自 a·x＋b），
#   再對所有有裂縫的影格：每個裂縫映到 IR 後，離最近熱點幾個模組寬（IR 模組短邊中位數），以及離最近任何模組。
#   對照：把裂縫配到別的影格的熱點（打亂），看距離分布。
import json, pathlib, sys, random
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
sys.path.insert(0, str(ROOT / 'code_releases' / 'hardneg-fb291de' / 'src'))
from spkit.data.labelme import load_train_gt  # noqa: E402
tr = ROOT / 'data/train/9_16_train_set/train'
gi = load_train_gt(str(tr), modalities=('IR',)); ge = load_train_gt(str(tr), modalities=('EO',))
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
si = {stem(k): k for k in gi}; se = {stem(k): k for k in ge}


def cen(o):
    p = np.asarray(o['points'], np.float32); c = p.mean(0); return c[0] / float(o['w']), c[1] / float(o['h'])


def short(o):
    (cx, cy), (w, h), a = cv2.minAreaRect(np.asarray(o['points'], np.float32)); return min(w, h)


F = {}
for s in si:
    if s not in se:
        continue
    cr = [cen(o) for o in ge[se[s]] if o['label'] == 'crack']
    hs = [cen(o) for o in gi[si[s]] if o['label'] == 'hotspot']
    mods = [o for o in gi[si[s]] if o['label'] in ('solar_panel', 'hotspot')]
    if not mods:
        continue
    w = float(mods[0]['w']); h = float(mods[0]['h'])
    ms = float(np.median([short(o) for o in mods]))
    F[s] = {'cr': cr, 'hs': hs, 'mod': ms / w, 'modh': ms / h, 'allc': [cen(o) for o in mods]}
one = [s for s, d in F.items() if len(d['cr']) == 1 and len(d['hs']) == 1]
X = np.array([F[s]['cr'][0] for s in one]); Y = np.array([F[s]['hs'][0] for s in one])
out = {'frames_1crack_1hot': len(one)}
if len(one) >= 5:
    ax = np.polyfit(X[:, 0], Y[:, 0], 1); ay = np.polyfit(X[:, 1], Y[:, 1], 1)
    out['fit_x'] = [round(float(v), 3) for v in ax]; out['fit_y'] = [round(float(v), 3) for v in ay]
    out['corr_x'] = round(float(np.corrcoef(X[:, 0], Y[:, 0])[0, 1]), 3); out['corr_y'] = round(float(np.corrcoef(X[:, 1], Y[:, 1])[0, 1]), 3)
    mp = lambda c: (ax[0] * c[0] + ax[1], ay[0] * c[1] + ay[1])  # noqa: E731

    def dist_mod(c, pts, d):
        if not pts:
            return None
        m = mp(c); dd = [np.hypot((m[0] - p[0]) / d['mod'], (m[1] - p[1]) / d['modh']) for p in pts]
        return float(min(dd))
    real = [dist_mod(c, F[s]['hs'], F[s]) for s in F for c in F[s]['cr'] if F[s]['hs']]
    nohot = sum(1 for s in F for c in F[s]['cr'] if not F[s]['hs'])
    rng = random.Random(1); keys = [s for s in F if F[s]['hs']]
    shuf = []
    for s in F:
        for c in F[s]['cr']:
            o = rng.choice(keys); shuf.append(dist_mod(c, F[o]['hs'], F[s]))
    q = lambda a: [round(float(np.percentile(a, p)), 2) for p in (10, 25, 50, 75, 90)]  # noqa: E731
    out['cracks_total'] = sum(len(d['cr']) for d in F.values()); out['cracks_in_frames_without_hotspot'] = nohot
    out['crack_to_nearest_hot_in_module_widths_q10_25_50_75_90'] = q(real)
    out['frac_within_0.5_module'] = round(float(np.mean(np.array(real) <= 0.5)), 3); out['frac_within_1_module'] = round(float(np.mean(np.array(real) <= 1.0)), 3)
    out['shuffled_q'] = q(shuf); out['shuffled_frac_within_0.5'] = round(float(np.mean(np.array(shuf) <= 0.5)), 3)
    hots_in_crack = [(s, c) for s in F if F[s]['cr'] for c in F[s]['hs']]
    back = []
    for s, c in hots_in_crack:
        # 反向：熱點離最近裂縫（裂縫映到 IR）
        dd = [np.hypot((mp(cc)[0] - c[0]) / F[s]['mod'], (mp(cc)[1] - c[1]) / F[s]['modh']) for cc in F[s]['cr']]
        back.append(min(dd))
    out['hot_in_crack_frames_to_nearest_crack_q'] = q(back); out['hot_frac_within_0.5_module_of_crack'] = round(float(np.mean(np.array(back) <= 0.5)), 3)
from spkit.data.splits import load_groups
grp = load_groups(str(ROOT / 'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
gof = (lambda s: grp.get(s) if isinstance(grp, dict) else None)
out['groups_type'] = type(grp).__name__; out['groups_example'] = str(list(grp.items())[:2] if isinstance(grp, dict) else grp)[:200]
per = {}
for s in F:
    g = str(gof(s))
    for c in F[s]['cr']:
        dd = None
        if F[s]['hs']:
            m = mp(c); dd = min(np.hypot((m[0] - p[0]) / F[s]['mod'], (m[1] - p[1]) / F[s]['modh']) for p in F[s]['hs'])
        e = per.setdefault(g, {'cracks': 0, 'crack_hot_same_module': 0, 'crack_frames': set()})
        e['cracks'] += 1; e['crack_hot_same_module'] += int(dd is not None and dd <= 0.5); e['crack_frames'].add(s)
out['per_group'] = {g: {'cracks': e['cracks'], 'crack_hot_same_module': e['crack_hot_same_module'], 'frames': len(e['crack_frames'])} for g, e in sorted(per.items())}
print(json.dumps(out, ensure_ascii=False))
