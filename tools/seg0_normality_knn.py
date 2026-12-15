# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（只用 CPU；唯讀，另寫分數檔、不覆寫）。可加 FEATS、K、MEM_FRAC、TRIM、OUT_DIR。
# 段 0 未知型熱點的「正常模型」分支（11/13：訓練集看不到的類型要有備用架構，設計與通過條件已先登記在 experiments.md）：
#   只學「正常長什麼樣」，偏離正常就算異常，不管是哪一種類型。記憶庫取自段 0 本身的正常模組，所以沒有域落差。
#   - 單位是實體模組：同一重拍群集的觀測取平均嵌入（單獨觀測就是自己），避免同一片的多次重拍互相遮蔽；查詢時排除自己的群集。
#   - 記憶庫只用 norm 集成（只用訓練集標註、沒用任何公開量測）群集平均分數最低 MEM_FRAC 的實體模組；不用任何量測群。
#   - 分數＝到記憶庫最近 K 個實體模組的平均餘弦距離；另做一輪「去掉記憶庫中自身分數最高 TRIM 的實體模組」後重算。
# 評估（量測群只在這裡用到，而且只用帶層級的成員與實測命中率）：
#   各參考群在全段 0 的排名百分位中位數、6 組群內對照的 AUC；norm 集成、共同訓練、舊 CNN、VLM 零樣本列在旁邊對照。
# 寫出：<OUT_DIR>/scores_knn_<特徵>_{p1,trim}.json（{影像鍵: {物件序: z}}，z＝(分數−中位數)/(1.4826·MAD)）。
import collections, json, os, pathlib, sys, time
import numpy as np

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
from spkit.ir_band_selection import anchor_threshold, select_band, select_vlm_band  # noqa: E402

FEATS = globals().get('FEATS', ['img_L18', 'last_L12', 'last_L18', 'last_L24', 'last_L30', 'last_L36'])
K = globals().get('K', 5); MEM_FRAC = globals().get('MEM_FRAC', 0.7); TRIM = globals().get('TRIM', 0.1)
OUT_DIR = ROOT/globals().get('OUT_DIR', 'runs/research_20261113/knn')
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
lg = lambda p: float(np.log(max(min(p, 1 - 1e-7), 1e-7) / (1 - max(min(p, 1 - 1e-7), 1e-7))))
t0 = time.time()
FD = ROOT/globals().get('FEAT_DIR', 'runs/vlm_feat_seg0_r1')  # 也可指向 tools/seg0_cls_embed.py 的輸出（FEATS = ['emb']）
index = [(k, int(i)) for k, i in load(FD/'index.json')]
pos = {m: n for n, m in enumerate(index)}
cid, units = {}, []
for v in load(ROOT/'runs/research_20261113/seg0_clusters_r08.json')['clusters']:
    members = [(k, int(i)) for k, i in v if (k, int(i)) in pos]
    if len(members) < 2:
        continue
    for m in members:
        cid[m] = len(units)
    units.append(members)
for m in index:
    if m not in cid:
        cid[m] = len(units); units.append([m])
nm = {(k, int(i)): float(v) for k, d in load(ROOT/'runs/research_20261113/scores_normens6_clmean.json').items() for i, v in d.items()}
unit_norm = np.array([np.mean([nm[m] for m in u if m in nm]) if any(m in nm for m in u) else np.nan for u in units])
thr = np.nanquantile(unit_norm, MEM_FRAC)
mem0 = np.nonzero(np.isfinite(unit_norm) & (unit_norm <= thr))[0]

# ---- 評估用的參考群（定義和 tools/ens_anchor_stats.py、tools/within_band_check.py 相同）----
det_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det = det_doc['pred']
colored = {k: v['colored'] for k, v in det_doc['raw'].items()}
cls = load(ROOT/'runs/submit/v5c/cls_ir.json'); rel_doc = load(ROOT/'runs/submit/v3/relhot_ir.json')
vlm = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']
v5c = load(ROOT/'runs/submit/v5c/submission.json')
chosen = lambda p: {(k, int(x['obj'])) for k, rows in p.items() for x in rows if x['p_det'] == 1.0}
t = anchor_threshold(det, cls, colored, vlm, quantile=0.2)
top = {cap: chosen(select_vlm_band(det, cls, rel_doc, colored, vlm, threshold=t, cnn_high=0.001, rel_max=0.5, cap=cap, min_size=100)[0])
       for cap in (400, 800, 1200)}
low = chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.01, cnn_high=0.05)) | \
    chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.001, cnn_high=0.01))
dis = {(k, i) for k, i in low if vlm[k][i] < t}
vlm2, band3, v9d = top[800] - top[400], top[1200] - top[800], top[400]
v9c = chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.0, cnn_high=0.001, rel_min=0.5))
st129 = {(k, int(i)) for k, i in load(ROOT/'runs/selftrain_seg0_r2/file3_candidates.json')['positions']} - dis - vlm2 - band3
nb = load(ROOT/'runs/selftrain_seg0_r2/next_batch.json')
rem321 = {(k, int(i)) for k, i in nb['remove']}; add100 = {(k, int(i)) for k, i in nb['add']}
rm216, rm105 = rem321 & v9d, rem321 - v9d
c210 = {(k, int(i)) for k, i in load(ROOT/'runs/featmodel_seg0_r1/c_batch_final.json')['add']}
c05 = {(k, i) for k in det for i, o in enumerate(v5c[k]) if o['label'] == 'hotspot' and colored[k]}
agree = low - dis
GROUPS = {'st129_non_v9c (norm 看不見, ≈0.5)': st129 - v9c, 'c05 (0.82)': c05, 'agree (0.616)': agree, 'add100 (高)': add100,
          'v9d_kept (≈0.45)': v9d - rm216, 'rm216 (低)': rm216, 'c210 (0.20)': c210, 'vlm2 (0.092)': vlm2,
          'v9c_rest (≈0.2)': v9c - st129, 'dis (0.189)': dis}
LOWS = ('rm216 (低)', 'c210 (0.20)', 'vlm2 (0.092)', 'v9c_rest (≈0.2)', 'dis (0.189)')
PAIRS = {'c05_rest>c05_rm105': (c05 - rm105, c05 & rm105), 'agree_rest>agree_rm105': (agree - rm105, agree & rm105),
         'st129_rest>st129_rm105': (st129 - rm105, st129 & rm105), 'add100>rm216': (add100, rm216),
         'st129&v9c>v9c_rest': (st129 & v9c, v9c - st129), 'agree>dis': (agree, dis)}


def evaluate(score):  # score: {觀測: 數值}，越高越像熱點
    keys = [m for m in index if m in score]
    vals = np.array([score[m] for m in keys]); order = vals.argsort().argsort() / max(len(vals) - 1, 1)
    pct = dict(zip(keys, order))
    g = {name: round(float(np.median([pct[m] for m in s if m in pct])), 3) for name, s in GROUPS.items()}

    def auc(a, b):
        a = np.array([score[m] for m in a if m in score]); b = np.array([score[m] for m in b if m in score])
        if not len(a) or not len(b):
            return None
        allv = np.r_[a, b]; r = allv.argsort().argsort() + 1.0
        return round(float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))), 3)
    w = {n: auc(x, y) for n, (x, y) in PAIRS.items()}
    # 通過條件（03:40 更正、看第二三步結果前登記）：已知熱點排得高，而且 norm 看不見的熱點排在每一個低命中群之上
    ok = g['c05 (0.82)'] >= 0.90 and g['agree (0.616)'] >= 0.90 and all(g['st129_non_v9c (norm 看不見, ≈0.5)'] > g[n] for n in LOWS)
    return {'pct_median': g, 'within_band_auc': w, 'mean_auc': round(float(np.mean([v for v in w.values() if v is not None])), 3), 'PASS': ok}


def zfile(name, score):
    v = np.array(list(score.values())); med = np.median(v); mad = 1.4826 * np.median(np.abs(v - med)) + 1e-9
    doc = {}
    for (k, i), s in score.items():
        doc.setdefault(k, {})[str(i)] = round(float((s - med) / mad), 4)
    p = OUT_DIR/f'scores_{name}.json'
    if not p.exists():
        p.write_text(json.dumps(doc), encoding='utf-8')


OUT_DIR.mkdir(parents=True, exist_ok=True)
results = {'units': len(units), 'multi_units': sum(len(u) > 1 for u in units), 'memory_units': int(len(mem0)), 'K': K, 'MEM_FRAC': MEM_FRAC, 'TRIM': TRIM}
ref = {'normens6_clmean': nm,
       'r9ens3_own': {(k, int(i)): float(v) for k, d in load(ROOT/'runs/research_20261113/scores_r9ens3_own.json').items() for i, v in d.items()},
       'oldcnn_own': {(k, int(i)): float(v) for k, d in load(ROOT/'runs/research_20261113/scores_oldcnn_own.json').items() for i, v in d.items()},
       'vlm_zero_shot': {(k, i): lg(vlm[k][i]) for k, i in index}}
results['reference'] = {n: evaluate(s) for n, s in ref.items()}


def knn(U, mem):
    S = U @ U[mem].T
    S[mem, np.arange(len(mem))] = -np.inf  # 查詢自己的實體模組不算
    kk = min(K, len(mem) - 1)
    topk = -np.partition(-S, kk - 1, axis=1)[:, :kk]
    return 1.0 - topk.mean(1)


for feat in FEATS:
    X = np.load(FD/f'{feat}.npy').astype(np.float32)
    if X.shape[0] != len(index):
        raise SystemExit(f'{feat}: rows {X.shape[0]} != index {len(index)}')
    X -= X.mean(0, keepdims=True); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    U = np.stack([X[[pos[m] for m in u]].mean(0) for u in units]); U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-8
    s1 = knn(U, mem0)
    keep = mem0[s1[mem0] <= np.quantile(s1[mem0], 1 - TRIM)]
    s2 = knn(U, keep)
    for tag, su in (('p1', s1), ('trim', s2)):
        score = {m: float(su[cid[m]]) for m in index}
        results[f'{feat}_{tag}'] = evaluate(score)
        zfile(f'knn_{feat}_{tag}', score)
    del X, U
results['sec'] = round(time.time() - t0)
print('NORMALITY_KNN', json.dumps(results, ensure_ascii=False))
