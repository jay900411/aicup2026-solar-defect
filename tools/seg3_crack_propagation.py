# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行（只用 CPU）。
# 段 3（EO）是同一場景反覆拍攝：G01 缺陷模組在 32 模組取景裡 30 張有 24 張被判裂縫。這裡把每種取景（依 EO 模組數分組）的影格
# 都對位到該取景「最常被判」的參考模組，逐張列出：參考位置上的模組、殘差（以模組短邊為單位）、各模型的判斷
# （B＝baseline 標記、d＝新偵測器 1280 每框只留最高分類別 ≥0.25、D＝新偵測器 1600 每類各自保留 ≥0.25），
# 以及新偵測器 1600 的分數和它在該影格所有模組中的名次（1＝該影格最高）。用來判斷哪些影格漏標了同一片缺陷模組。
# 只用測試影像推論與我們自己的預測，不讀任何標註。
import collections, json, os, pathlib, statistics, sys
import numpy as np

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
det_eo = load(ROOT/'runs/submit/v5c/det_eo_base.json')['pred']
J = load(ROOT/'runs/research_20261110/joint_mc3_test_scores.json')['scores']['argmax']
V = load(ROOT/'runs/research_20261110/joint_mc3_variants.json')['scores']['EO_1600']['IoU>=0.5']
base = {(k, int(r['obj'])) for k, rows in load(ROOT/'runs/submit/v5c/pdet_eo_base.json').items() if k in det_eo for r in rows if r['p_det'] == 1.0}
seg3 = next(sg for sg in load(ROOT/'runs/explore/test_segments.json') if sg['seg'] == 3)
key_of = {pathlib.Path(k).stem: k for k in det_eo}
frames = [key_of[f] for f in seg3['frames'] if f in key_of]


def centers(k):
    return np.array([np.mean(np.asarray(o['points'], float), axis=0) for o in det_eo[k]])


def short_side(k):
    s = []
    for o in det_eo[k]:
        p = np.asarray(o['points'], float); a, b = np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[1]); s.append(min(a, b))
    return float(np.median(s))


def flags(k, i):
    return ''.join(c for c, on in (('B', (k, i) in base), ('d', J[k][i] >= 0.25), ('D', V[k][i] >= 0.25)) if on) or '-'


def align_point(k_ref, k, p_ref):
    """把參考影格的點 p_ref 對到影格 k：模組中心最近鄰平移的中位數，再用一對一匹配做仿射。回傳 (k 上的點, 匹配數)。"""
    c0, c1 = centers(k_ref), centers(k); short = short_side(k_ref)
    d = np.linalg.norm(c0[:, None] - c1[None], axis=2)
    shift = np.median(c1[d.argmin(1)] - c0, axis=0)
    d = np.linalg.norm((c0 + shift)[:, None] - c1[None], axis=2)
    nn = d.argmin(1); back = d.argmin(0)
    pairs = [(i, int(nn[i])) for i in range(len(c0)) if d[i, nn[i]] < short and back[nn[i]] == i]
    if len(pairs) < 6:
        return p_ref + shift, len(pairs)
    X = np.c_[c0[[i for i, _ in pairs]], np.ones(len(pairs))]; A, *_ = np.linalg.lstsq(X, c1[[j for _, j in pairs]], rcond=None)
    return np.r_[p_ref, 1.0] @ A, len(pairs)


groups = collections.defaultdict(list)
for k in frames:
    groups[len(det_eo[k])].append(k)
report = {}
for n_mod, ks in sorted(groups.items(), key=lambda kv: -len(kv[1])):
    if len(ks) < 5:
        continue
    flagged = collections.Counter((k, i) for k in ks for i in range(len(det_eo[k])) if flags(k, i) != '-')
    if not flagged:
        report[str(n_mod)] = {'frames': len(ks), 'note': 'no flagged module'}; continue
    # 參考：被最多模型同時判的模組（同分取 1600 分數高者）
    (k_ref, i_ref) = max(flagged, key=lambda ki: (len(flags(*ki)), V[ki[0]][ki[1]]))
    p_ref = centers(k_ref)[i_ref]
    rows = []
    for k in ks:
        p, n_pairs = (p_ref, len(det_eo[k])) if k == k_ref else align_point(k_ref, k, p_ref)
        c = centers(k); dd = np.linalg.norm(c - p, axis=1); j = int(dd.argmin()); u = float(dd[j]) / short_side(k)
        rank = 1 + sum(V[k][x] > V[k][j] for x in range(len(det_eo[k])))
        rows.append({'frame': pathlib.Path(k).stem, 'obj': j, 'dist_side': round(u, 2), 'pairs': n_pairs, 'flags': flags(k, j),
                     'v1600': round(V[k][j], 4), 'rank1600': rank, 'j1280': round(J[k][j], 4),
                     'other_flagged': [x for x in range(len(det_eo[k])) if x != j and flags(k, x) != '-']})
    unflagged_near = [r for r in rows if r['flags'] == '-' and r['dist_side'] < 0.5]
    report[str(n_mod)] = {'frames': len(ks), 'reference': f'{pathlib.Path(k_ref).stem}:{i_ref} ({flags(k_ref, i_ref)})',
                          'flagged_at_ref': sum(r['flags'] != '-' for r in rows), 'unflagged_near_ref': len(unflagged_near),
                          'unflagged_near_ref_rank1600_is_1': sum(r['rank1600'] == 1 for r in unflagged_near),
                          'far_from_ref(>=0.5 side)': sum(r['dist_side'] >= 0.5 for r in rows), 'rows': rows}
print(json.dumps(report, ensure_ascii=False, indent=1))
