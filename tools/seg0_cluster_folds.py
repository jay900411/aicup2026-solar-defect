# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（只用 CPU）。可加 K、R_ACC、OUT。
# 段 0 的分折（取代按構圖分折）：段 0 是重拍同一批模組，r_desc ≥ R_ACC 的重拍對把 164 張裡的 148 張串成一個連通塊，
#   「整塊同一折」分不成 K 折。這裡把影格當節點、重拍對當邊（權重＝對到的模組數），對大連通塊做遞迴頻譜二分
#   （正規化拉普拉斯的 Fiedler 向量，依模組數取加權中位數切開），切成 K 塊；小連通塊依序補到模組數最少的那一折。
#   跨折的重拍仍會有一些（切口上的），訓練時再用 selftrain_seg0.py --purge-clusters 清掉。
# 寫出（不覆寫）：OUT＝{影像鍵: 折}；並回報跨折的重拍對、跨折的模組對應、各折影格數與模組數。
import collections, json, os, pathlib, sys
import numpy as np

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
K = globals().get('K', 4); R_ACC = globals().get('R_ACC', 0.8)
OUT = ROOT/globals().get('OUT', 'runs/research_20261113/seg0_folds_spectral4.json')
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
d = load(ROOT/'runs/research_20261113/seg0_dup_pairs_v2.json')
det = load(ROOT/'runs/submit/v5c/det_ir.json')['pred']
key_of = {pathlib.Path(k).stem: k for k in det if pathlib.Path(k).stem in d['n_modules']}
nmod = d['n_modules']
acc = [p for p in d['pairs'] if p['r_desc'] >= R_ACC]
W = collections.defaultdict(float)
for p in acc:
    W[(p['k1'], p['k2'])] += len(p['i1']); W[(p['k2'], p['k1'])] += len(p['i1'])
adj = collections.defaultdict(set)
for a_, b_ in W:
    adj[a_].add(b_)
seen, comps = set(), []
for s in nmod:
    if s in seen:
        continue
    st, comp = [s], []
    seen.add(s)
    while st:
        x = st.pop(); comp.append(x)
        for y in adj[x]:
            if y not in seen:
                seen.add(y); st.append(y)
    comps.append(comp)
comps.sort(key=lambda c: -sum(nmod[s] for s in c))


def bisect(nodes):
    idx = {s: n for n, s in enumerate(nodes)}
    A = np.zeros((len(nodes), len(nodes)))
    for (a_, b_), w in W.items():
        if a_ in idx and b_ in idx:
            A[idx[a_], idx[b_]] = w
    deg = A.sum(1); deg[deg == 0] = 1e-9
    Dm = np.diag(1 / np.sqrt(deg)); L = np.eye(len(nodes)) - Dm @ A @ Dm
    vals, vecs = np.linalg.eigh(L)
    fied = Dm @ vecs[:, 1]
    order = [nodes[n] for n in np.argsort(fied)]
    tot = sum(nmod[s] for s in order); acc_w = 0; cut = len(order) // 2
    for n, s in enumerate(order):
        acc_w += nmod[s]
        if acc_w >= tot / 2:
            cut = n + 1; break
    return order[:cut], order[cut:]


parts = [comps[0]]
while len(parts) < K:
    parts.sort(key=lambda c: -sum(nmod[s] for s in c))
    big = parts.pop(0); l, r = bisect(big); parts += [l, r]
fold = {}
for f, part in enumerate(parts):
    for s in part:
        fold[s] = f
load_m = [sum(nmod[s] for s in part) for part in parts]
for comp in comps[1:]:
    f = int(np.argmin(load_m))
    for s in comp:
        fold[s] = f
    load_m[f] += sum(nmod[s] for s in comp)
cross = [p for p in acc if fold[p['k1']] != fold[p['k2']]]
doc = {key_of[s]: f for s, f in fold.items()}
if not OUT.exists():
    OUT.write_text(json.dumps(doc), encoding='utf-8')
print('FOLDS', json.dumps({'K': K, 'components_top': sorted((len(c) for c in comps), reverse=True)[:6],
                           'fold_frames': [sum(1 for v in fold.values() if v == f) for f in range(K)], 'fold_modules': load_m,
                           'pairs_total': len(acc), 'pairs_crossing': len(cross),
                           'module_matches_crossing': sum(len(p['i1']) for p in cross), 'module_matches_total': sum(len(p['i1']) for p in acc),
                           'written': str(OUT.relative_to(ROOT)) if OUT.exists() else None}, ensure_ascii=False))
