"""Local, read-only stage 1: freeze the refined-arm addition list and compute both ends from the ledger.
Frozen before anyone looks: arm old_full_low_approved (mean of per-seed ranks), pool = v39a segment-0 IR modules labelled normal,
exclude the 21 frames whose object counts differ from the scored crops, exclude modules within 1.3 x 61 px of a v39a flag in the
same frame and modules on an entity that already has a flag, keep one module per entity (highest rank), K = 40.
"""
import hashlib, json, math, os, pathlib, statistics, sys
from collections import Counter
W = pathlib.Path(sys.argv[1]); T = pathlib.Path(os.environ['AICUP_WORK']); J = T/'v20/hn_r1'; K = 40; ARM = 'old_full_low_approved'
sys.path.insert(0, str(W/'tools/seg0_blob'))
raw = (pathlib.Path.home()/'Downloads/aicup_upload/v39a_v35d_plus_v38c_seg0boxes/submission.json').read_bytes(); assert hashlib.md5(raw).hexdigest() == '175588b7494a20e66cf10364f2b77a5b'
v39 = json.loads(raw); segs = json.loads((W/'docs/ops/test_segments.json').read_text(encoding='utf-8'))
seg0 = {pathlib.Path(f).stem for s in segs if s['seg'] == 0 for f in s['frames']}; key_of_img = {pathlib.Path(k).stem: k for k in v39 if '/IR/' in k}
flags = {f'{pathlib.Path(k).stem}|{j}' for k, v in v39.items() if '/IR/' in k and pathlib.Path(k).stem in seg0 for j, o in enumerate(v) if o['label'] == 'hotspot'}
SC = json.loads((J/'scale_trials_seg0_scores.json').read_text(encoding='utf-8'))[ARM]
vcount = Counter({pathlib.Path(k).stem: len(o) for k, o in v39.items() if '/IR/' in k and pathlib.Path(k).stem in seg0}); scount = Counter(k.split('|')[0] for k in SC)
mism = {f for f in vcount if vcount[f] != scount[f]}; assert len(mism) == 21
cent = lambda pts: (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))  # noqa: E731
cl = json.loads((T/'v17/rankens/research_20261113/seg0_clusters_r08.json').read_text(encoding='utf-8'))['clusters']
ent = {f'{pathlib.Path(k).stem}|{int(i)}': f'e{ci}' for ci, m_ in enumerate(cl) for k, i in m_}; flag_ent = {ent[k] for k in flags if k in ent}

def rank01(a):
    o = sorted(range(len(a)), key=lambda i: a[i]); r = [0.0] * len(a)
    for n, i in enumerate(o):
        r[i] = n / (len(a) - 1)
    return r

keys = list(SC); mr = dict(zip(keys, [statistics.fmean(z) for z in zip(*[rank01([SC[k][s] for k in keys]) for s in range(3)])]))
def adjacent(k):
    fr, j = k.split('|'); img = key_of_img[fr]; c = cent(v39[img][int(j)]['points'])
    return any(math.hypot(cent(o['points'])[0] - c[0], cent(o['points'])[1] - c[1]) <= 1.3 * 61 for jj, o in enumerate(v39[img]) if o['label'] == 'hotspot' and jj != int(j))
pool = [k for k in keys if k.split('|')[0] in seg0 and k.split('|')[0] not in mism and k not in flags]
seen = set(); sel = []
for k in sorted(pool, key=lambda k: (-mr[k], k)):
    e = ent.get(k, k)
    if e in flag_ent or e in seen or adjacent(k):
        continue
    seen.add(e); sel.append(k)
    if len(sel) == K:
        break
# measured batches: additions from bags_f0055; removals via v36a_null (as build_v44a.py) plus the later removal lists
import v36a_null
bags = json.loads((T/'v20/bags_f0055.json').read_text(encoding='utf-8'))['bags']; add_last = {}
for b in sorted(bags, key=lambda b: b['order']):
    if b.get('kind') == 'add' and b.get('rate') is not None:
        for x in b.get('add') or []:
            fr, o = (x.split('|') if isinstance(x, str) else (x[0], x[1])); add_last[f'{pathlib.Path(fr).stem}|{int(o)}'] = (b['name'], float(b['rate']))
L = lambda n: set(json.loads((W/'docs/ops'/n).read_text(encoding='utf-8')))  # noqa: E731
rm_last = dict(v36a_null.last)
for k in L('v35c_list_20261129.json'):
    rm_last.setdefault(k, ('v35c removed', 0.32))
B = json.loads((J/'b_seg0_scores.json').read_text())['scores']
# reference rate for never-measured modules: past addition batches whose seg-0 members B was very sure were normal (median B log-prob < log 0.05)
ref = []
for b in bags:
    if b.get('kind') != 'add' or b.get('rate') is None or not (0 <= float(b['rate']) <= 1):
        continue
    mem = [f'{pathlib.Path(x.split("|")[0] if isinstance(x, str) else x[0]).stem}|{int(x.split("|")[1] if isinstance(x, str) else x[1])}' for x in b.get('add') or []]
    bs = sorted(B[k] for k in mem if k in B)
    if len(bs) >= 10 and bs[len(bs) // 2] < math.log(0.05):
        ref.append((b['name'], round(float(b['rate']), 3), len(bs), round(bs[len(bs) // 2], 2)))
in_add = [(k, add_last[k]) for k in sel if k in add_last]; in_rm = [(k, rm_last[k]) for k in sel if k in rm_last and k not in add_last]
ref_rates = [r for _, r, _, _ in ref]; lo_ref, hi_ref = (min(ref_rates), max(ref_rates)) if ref_rates else (None, None)
pooled = sum(r * n for _, r, n, _ in ref) / sum(n for _, _, n, _ in ref) if ref else None
nul = [(add_last[k][1] if k in add_last else rm_last[k][1] if k in rm_last else pooled) for k in sel]
# public score conversion (0.55 / 0.37 set, as build_v44a.py)
clsof = {pathlib.Path(f).stem: ('seg0' if s['seg'] == 0 else ('gray' if s['colored'] == 0 else 'other')) for s in segs for f in s['frames']}
nh = Counter()
for k, v in v39.items():
    if '/IR/' in k:
        nh[clsof[pathlib.Path(k).stem]] += sum(o['label'] == 'hotspot' for o in v)
HOT, NOR, CRK = 0.69115, 0.94317, 0.92636; f0, fg = 0.55, 0.37
P = f0 * nh['seg0'] + 0.40 * nh['other'] + fg * nh['gray']; G = 1225 * fg; T0 = HOT * (P + G) / 2
total = lambda h: 0.3 + 0.7 * (NOR + 2 * (T0 + 0.94 * h * f0 * K) / (P + f0 * K + G) + CRK) / 3  # noqa: E731
print(json.dumps({'arm': ARM, 'K': len(sel), 'selected': sel, 'distinct_frames': len({k.split('|')[0] for k in sel}), 'B_logprob_median': round(statistics.median(B.get(k, -99) for k in sel), 2),
                  'in_past_add_batches': Counter(n for _, (n, _) in in_add), 'in_measured_removals': Counter(n for _, (n, _) in in_rm),
                  'reference_add_batches_B_sure_normal': ref, 'reference_range': [lo_ref, hi_ref], 'reference_pooled': round(pooled, 3) if pooled is not None else None,
                  'null_batch_informed': round(statistics.fmean(nul), 3), 'break_even': round(HOT / (2 * 0.94), 3),
                  'expected_public_total': {str(h): round(total(h), 5) for h in sorted({0.05, lo_ref or 0, round(statistics.fmean(nul), 3), hi_ref or 0, round(HOT / 1.88, 3), 0.45, 0.55})},
                  'v39a_public': 0.8974961, 'conversion': 'f0 0.55 / fg 0.37 / other 0.40, as build_v44a.py'}, ensure_ascii=False, default=list))
json.dump({'arm': ARM, 'K': K, 'selected': sel}, (J/'adds_refined_low40.json').open('x'))
