"""段 0 重拍群集（tools/seg0_duplicate_scenes.py 第二版的輸出）× 某份提交的熱點判斷：同一實體模組的判斷一致性。
用法（本機，只用 CPU）：python3 -I tools/seg0_dup_consistency.py <seg0_dup_pairs_v2.json> <submission.json> [R_ACC=0.8] [out.json]
  1. r_desc ≥ R_ACC 的影格對才接受；對到的模組用 union-find 串成實體模組；同一張影格出現兩次的群集＝串錯，整群不用。
  2. 核對提交檔的模組序和偵測框序一致（每張影格模組數相同、重建的 B 與提交檔熱點高度重疊）。
  3. 每個實體模組：觀測次數、在提交檔判熱點的次數 → 全部／沒有／部分；部分一致的群集裡沒判熱點的觀測＝補判候選。
  4. 補判候選的量測群歸屬、三種子集成分數、是否靠近影像邊緣；今天上傳的兩段（r9b100／r9b200）有多少是 B 熱點的重拍。
只用我們自己的預測、偵測框、模型分數與帶層級的量測群成員；不讀任何標註或逐個公開分數。"""
import collections
import json
import math
import pathlib
import statistics
import sys

pairs_path, sub_path = sys.argv[1], sys.argv[2]
R_ACC = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8
out_path = sys.argv[4] if len(sys.argv) > 4 else None
d = json.loads(pathlib.Path(pairs_path).read_text(encoding='utf-8'))
sub = json.loads(pathlib.Path(sub_path).read_text(encoding='utf-8'))
nmod = d['n_modules']
ir = {pathlib.Path(k).stem: v for k, v in sub.items() if '/IR/' in k and pathlib.Path(k).stem in nmod}
mismatch = [s for s, n in nmod.items() if s not in ir or len(ir[s]) != n]
B = {(s, i) for s in nmod for i, o in enumerate(ir.get(s, [])) if o['label'] == 'hotspot'}
bands = {k: {tuple(x) for x in v} for k, v in d['bands'].items()}
ens = d['ens3_logit']
MEASURED = ('c05', 'agree', 'dis', 'vlm2', 'v9c', 'v9d', 'st129', 'rm105', 'c210')
RATE = {'c05': 0.82, 'agree': 0.616, 'dis': 0.189, 'vlm2': 0.092, 'v9c': 0.26, 'v9d': 0.33, 'st129': 0.445, 'rm105': 0.18, 'c210': 0.20}
pts_all = [p for s in nmod for o in ir.get(s, []) for p in o['points']]
W, H = (float(math.ceil(max(x for x, _ in pts_all))), float(math.ceil(max(y for _, y in pts_all)))) if pts_all else (0.0, 0.0)


def near_edge(s, i, frac=0.15):
    p = ir[s][i]['points']; short = min(math.dist(p[1], p[0]), math.dist(p[2], p[1]))
    m = frac * short; xs = [q[0] for q in p]; ys = [q[1] for q in p]
    return bool(min(xs) < m or min(ys) < m or max(xs) > W - m or max(ys) > H - m)


parent = {}


def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x


acc = [p for p in d['pairs'] if p['r_desc'] >= R_ACC]
for p in acc:
    for a, b in zip(p['i1'], p['i2']):
        ra, rb = find((p['k1'], a)), find((p['k2'], b))
        if ra != rb:
            parent[ra] = rb
cl = collections.defaultdict(list)
for s, n in nmod.items():
    for i in range(n):
        cl[find((s, i))].append((s, i))
multi = [v for v in cl.values() if len(v) > 1]
conflict = [v for v in multi if len({s for s, _ in v}) < len(v)]
good = [v for v in multi if len({s for s, _ in v}) == len(v)]
cat = collections.Counter(); cands = []; removes = []
for v in good:
    nb = sum(m in B for m in v)
    cat['all_B' if nb == len(v) else ('no_B' if nb == 0 else 'partial')] += 1
    if 0 < nb < len(v):
        for m in v:
            if m not in B:
                cands.append({'m': list(m), 'cluster_n': len(v), 'cluster_nB': nb, 'ens': ens[m[0]][m[1]],
                              'bands': [b for b in bands if m in bands[b]], 'edge': near_edge(*m),
                              'twin_bands': sorted({b for t in v if t != m for b in MEASURED if t in bands[b]})})
            elif nb == 1:
                removes.append({'m': list(m), 'cluster_n': len(v), 'ens': ens[m[0]][m[1]], 'bands': [b for b in bands if m in bands[b]], 'edge': near_edge(*m)})
of = {m: c for c in good for m in c}
twin_B = lambda m: (sum(t in B for t in of[m] if t != m), len(of[m]) - 1) if m in of else (0, 0)
band_twin = {}
for b in MEASURED + ('r9b100', 'r9b200', 'add100', 'rm216'):
    mem = bands[b]; tw = [twin_B(m) for m in mem]
    with_tw = [x for x in tw if x[1] > 0]
    band_twin[b] = {'n': len(mem), 'rate': RATE.get(b), 'frac_with_twin': round(len(with_tw) / max(len(mem), 1), 3),
                    'frac_with_B_twin': round(sum(1 for x in with_tw if x[0] > 0) / max(len(mem), 1), 3),
                    'mean_twinB_share': round(statistics.mean([x[0] / x[1] for x in with_tw]), 3) if with_tw else None,
                    'in_B': sum(1 for m in mem if m in B)}
ens_c = sorted(c['ens'] for c in cands if c['ens'] is not None)
pct = lambda v, q: v[min(len(v) - 1, int(round(q / 100 * (len(v) - 1))))]
summ = {'R_ACC': R_ACC, 'image_wh_est': [W, H], 'module_count_mismatch_frames': len(mismatch), 'B_seg0': len(B),
        'B_vs_rebuilt_H_B': {'both': len(B & bands['H_B']), 'only_sub': len(B - bands['H_B']), 'only_rebuilt': len(bands['H_B'] - B)},
        'pairs_accepted': len(acc), 'pairs_same_n': sum(p['same_n'] for p in acc),
        'clusters_multi': len(multi), 'clusters_conflict': len(conflict), 'obs_in_conflict': sum(len(v) for v in conflict),
        'clusters_good': len(good), 'obs_in_good': sum(len(v) for v in good),
        'cluster_size_hist': dict(sorted(collections.Counter(len(v) for v in good).items())),
        'B_obs_in_good_clusters': sum(1 for v in good for m in v if m in B),
        'cluster_category': dict(cat), 'add_candidates': len(cands), 'add_cand_not_edge': sum(not c['edge'] for c in cands),
        'add_cand_by_nB_share': dict(sorted(collections.Counter(f"{c['cluster_nB']}/{c['cluster_n']}" for c in cands).items(), key=lambda kv: -kv[1])[:15]),
        'add_cand_measured': sum(1 for c in cands if any(b in MEASURED for b in c['bands'])),
        'add_cand_band_hist': dict(collections.Counter(b for c in cands for b in c['bands']).most_common()),
        'add_cand_ens_logit_q10_50_90': [round(pct(ens_c, q), 2) for q in (10, 50, 90)] if ens_c else None,
        'add_cand_twin_band_hist': dict(collections.Counter(b for c in cands for b in c['twin_bands']).most_common()),
        'singleton_B_in_partial_clusters (remove-ish)': len(removes),
        'band_twin_evidence': band_twin}
print(json.dumps(summ, ensure_ascii=False, indent=1))
if out_path:
    pathlib.Path(out_path).write_text(json.dumps({'summary': summ, 'clusters_good': good, 'add_candidates': cands, 'removes': removes}), encoding='utf-8')
