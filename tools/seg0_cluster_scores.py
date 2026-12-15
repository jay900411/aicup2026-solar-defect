# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（只用 CPU）。可加 R_ACC、PAIRS_FILE、OUT_DIR。
# 段 0 同一實體模組（重拍群集）的分數合併：把每個來源的熱點 logit 換成「所屬實體模組全部觀測的平均」（單獨觀測不變）。
#   群集：tools/seg0_duplicate_scenes.py 第二版的影格對，r_desc ≥ R_ACC 才接受；union-find 後同一張影格出現兩次的群集（串錯）整群拆回單獨觀測。
#   來源：norm=image 6 模型集成（只用訓練集標註，沒用任何公開量測，可當獨立檢驗）、舊 CNN v3a（同樣獨立）、
#         第三圈共同訓練三種子集成（用了量測群當標籤，而且重拍跨構圖＝跨折，分數經重拍洩漏，只當參考）。
# 寫出（不覆寫）：<OUT_DIR>/seg0_clusters_r08.json（影像鍵＋物件序的群集）、scores_<來源>_{own,clmean}.json（{影像鍵: {物件序: logit}}）。
# 只用我們自己的預測、偵測框與模型分數，不讀任何標註或公開分數。
import collections, json, os, pathlib, sys
import numpy as np

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
R_ACC = globals().get('R_ACC', 0.8)
PAIRS_FILE = globals().get('PAIRS_FILE', 'runs/research_20261113/seg0_dup_pairs_v2.json')
OUT_DIR = ROOT/globals().get('OUT_DIR', 'runs/research_20261113')
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
lg = lambda p: float(np.log(max(min(p, 1 - 1e-7), 1e-7) / (1 - max(min(p, 1 - 1e-7), 1e-7))))
d = load(ROOT/PAIRS_FILE)
det = load(ROOT/'runs/submit/v5c/det_ir.json')['pred']
key_of = {pathlib.Path(k).stem: k for k in det if pathlib.Path(k).stem in d['n_modules']}
assert len(key_of) == len(d['n_modules']), 'seg-0 frame keys missing'
assert all(len(det[key_of[s]]) == n for s, n in d['n_modules'].items()), 'module count mismatch'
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
for s, n in d['n_modules'].items():
    for i in range(n):
        cl[find((s, i))].append((key_of[s], i))
clusters = []
for v in cl.values():
    if len({k for k, _ in v}) == len(v):
        clusters.append(v)
    else:
        clusters.extend([[m] for m in v])  # 串錯：拆回單獨觀測
cls_doc = load(ROOT/'runs/submit/v5c/cls_ir.json')
seg_keys = set(key_of.values())
SRC = {
    'normens6': {(k, int(i)): float(v) for k, dd in load(ROOT/'runs/research_20261112/scores_ens_seeds_e8e12.json').items() for i, v in dd.items()},
    'oldcnn': {(k, int(o['obj'])): lg(o['p_cls'][1]) for k, rows in cls_doc.items() if k in seg_keys for o in rows},
    'r9ens3': {(k, int(i)): float(v) for k, dd in load(ROOT/'runs/research_20261112/scores_r9_ens3.json').items() for i, v in dd.items()},
}
written = []


def write(name, sc):
    p = OUT_DIR/f'scores_{name}.json'
    if p.exists():
        return
    doc = {}
    for (k, i), v in sc.items():
        doc.setdefault(k, {})[str(i)] = round(float(v), 5)
    p.write_text(json.dumps(doc), encoding='utf-8'); written.append(p.name)


OUT_DIR.mkdir(parents=True, exist_ok=True)
cp = OUT_DIR/'seg0_clusters_r08.json'
if not cp.exists():
    cp.write_text(json.dumps({'R_ACC': R_ACC, 'clusters': [[[k, i] for k, i in v] for v in clusters if len(v) > 1]}), encoding='utf-8'); written.append(cp.name)
stats = {}
for name, sc in SRC.items():
    own = {m: sc[m] for v in clusters for m in v if m in sc}
    clmean = {}
    for v in clusters:
        vals = [sc[m] for m in v if m in sc]
        if not vals:
            continue
        mu = float(np.mean(vals))
        for m in v:
            if m in sc:
                clmean[m] = mu
    write(f'{name}_own', own); write(f'{name}_clmean', clmean)
    stats[name] = {'n': len(own), 'n_in_multi': sum(1 for v in clusters if len(v) > 1 for m in v if m in sc)}
print('CLUSTER_SCORES', json.dumps({'R_ACC': R_ACC, 'pairs_accepted': len(acc), 'clusters_multi': sum(1 for v in clusters if len(v) > 1),
                                    'obs_in_multi': sum(len(v) for v in clusters if len(v) > 1), 'sources': stats, 'written': written}, ensure_ascii=False))
