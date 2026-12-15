"""段 0「同一實體模組補判」量測帶：選候選，並算出上傳前要登記的預測（本機、純 Python）。
用法：python3 -I tools/seg0_completion_band.py <dup_consistency.json> <seg0_dup_pairs_v2.json> <底版 submission.json> <out_dir> [UNMEASURED_PRIOR=0.30]
候選（11/13 收緊版）：所屬實體模組（r_desc ≥ 0.8 的群集、沒有串錯）至少 2 個觀測在底版判熱點、而且占比 ≥ 0.5，
  本身沒判熱點、不靠近影像邊緣（模組短邊 15% 內）、不在第 2 份已加入的 100 個裡。
登記的三個數字：
  H0（標註逐張獨立）：每個候選的命中機率＝它所在最具體量測群的實測命中率；沒量過的用 UNMEASURED_PRIOR。
  H1（同一實體模組每張標註一致）：每個候選的命中機率＝同群集裡底版熱點觀測的量測群命中率平均（沒量過的 B 熱點用 B 的整體精確率 0.69）。
  上限：九群的實測總命中數（命中率×群大小）限制了候選中屬於該群者最多能有幾個命中。
只用我們自己的預測、帶層級的量測與模型分數；不讀任何標註或逐個公開分數。"""
import collections
import json
import pathlib
import sys

dc = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))
pairs = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding='utf-8'))
sub = json.loads(pathlib.Path(sys.argv[3]).read_text(encoding='utf-8'))
out_dir = pathlib.Path(sys.argv[4])
UNMEAS = float(sys.argv[5]) if len(sys.argv) > 5 else 0.30
nmod = pairs['n_modules']
key_of = {pathlib.Path(k).stem: k for k in sub if '/IR/' in k and pathlib.Path(k).stem in nmod}
B = {(s, i) for s in nmod for i, o in enumerate(sub[key_of[s]]) if o['label'] == 'hotspot'}
bands = {b: {tuple(x) for x in v} for b, v in pairs['bands'].items()}
# 最具體的量測群優先（子集在前）；rm216 ⊂ v9d，沒有單獨實測，用 v9d 的分解估計 0.24（假設，未驗證）
ORDER = [('rm105', 0.18), ('rm216', 0.24), ('dis', 0.189), ('vlm2', 0.092), ('c210', 0.20), ('v9c', 0.26), ('st129', 0.445),
         ('v9d', 0.33), ('agree', 0.616), ('c05', 0.82)]
RATE9 = {'c05': 0.82, 'agree': 0.616, 'dis': 0.189, 'vlm2': 0.092, 'v9c': 0.26, 'v9d': 0.33, 'st129': 0.445, 'rm105': 0.18, 'c210': 0.20}


def prior(m, default):
    for b, r in ORDER:
        if m in bands[b]:
            return b, r
    return None, default


edge = {tuple(c['m']): c['edge'] for c in dc['add_candidates']}
file2 = bands['r9b100']
cands, skipped = [], collections.Counter()
for v in dc['clusters_good']:
    t = [tuple(m) for m in v]
    nb = sum(m in B for m in t)
    if nb < 2 or nb / len(t) < 0.5 or nb == len(t):
        continue
    h1 = sum(prior(m, 0.69)[1] for m in t if m in B) / nb
    for m in t:
        if m in B:
            continue
        if edge.get(m, False):
            skipped['edge'] += 1; continue
        if m in file2:
            skipped['in_file2'] += 1; continue
        b0, p0 = prior(m, UNMEAS)
        cands.append({'m': m, 'band': b0, 'p_h0': p0, 'p_h1': h1, 'cluster_n': len(t), 'cluster_nB': nb})
N = len(cands)
by_band = collections.Counter(c['band'] for c in cands)
ceil_hits = 0.0
ceil_detail = {}
for b, n_c in by_band.items():
    if b is None:
        ceil_hits += n_c; ceil_detail['unmeasured'] = n_c; continue
    if b in RATE9:
        cap = RATE9[b] * len(bands[b])
    else:  # rm216：v9d 的實測總命中數也限制它
        cap = RATE9['v9d'] * len(bands['v9d'])
    ceil_detail[b] = [n_c, round(cap, 1)]
    ceil_hits += min(n_c, cap)
h0 = sum(c['p_h0'] for c in cands) / N if N else None
h1 = sum(c['p_h1'] for c in cands) / N if N else None
h0_lo = sum((0.2 if c['band'] is None else c['p_h0']) for c in cands) / N if N else None
h0_hi = sum((0.45 if c['band'] is None else c['p_h0']) for c in cands) / N if N else None
positions = sorted([key_of[c['m'][0]], c['m'][1]] for c in cands)
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir/'completion_batch.json').write_text(json.dumps({'add': positions, 'remove': []}), encoding='utf-8')
(out_dir/'completion_candidates.json').write_text(json.dumps(cands), encoding='utf-8')
print(json.dumps({'N': N, 'skipped': dict(skipped), 'clusters_used': len({(c['cluster_n'], c['cluster_nB'], c['p_h1']) for c in cands}),
                  'by_band': dict(by_band), 'H0_pred': round(h0, 3) if N else None, 'H0_range_unmeasured_0.2_0.45': [round(h0_lo, 3), round(h0_hi, 3)] if N else None,
                  'H1_pred': round(h1, 3) if N else None, 'ceiling_rate': round(ceil_hits / N, 3) if N else None, 'ceiling_detail': ceil_detail,
                  'cluster_share_hist': dict(collections.Counter(f"{c['cluster_nB']}/{c['cluster_n']}" for c in cands).most_common(12))},
                 ensure_ascii=False, indent=1))
