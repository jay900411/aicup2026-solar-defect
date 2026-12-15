# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行（只用 CPU）。
# 段 0（164 張偽彩色、密集陣列）同一種取景重複很多次。把模組數相同的影格互相對位（先平移、再仿射），追蹤同一片模組：
#   (1) 對位後的殘差（像素、模組邊長的比例）→ 框的逐張雜訊有多大；
#   (2) 同一片模組在各影格的熱點判斷是否一致、CNN 分數的離散程度 → 跨影格整合的空間。
# 只用測試影像推論與我們自己的預測，不讀任何標註。
import collections, json, os, pathlib, statistics, sys
import numpy as np

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
det_ir = load(ROOT/'runs/submit/v5c/det_ir.json')['pred']
cls_ir = load(ROOT/'runs/submit/v5c/cls_ir.json')
v10 = load(ROOT/'runs/submit/v10/submission.json')
stem_ir = {pathlib.Path(k).stem: k for k in det_ir}
seg0 = next(sg for sg in load(ROOT/'runs/explore/test_segments.json') if sg['seg'] == 0)
frames = [stem_ir[f] for f in seg0['frames'] if f in stem_ir]
cnn = {k: {r['obj']: r['p_cls'][1] for r in cls_ir[k]} for k in frames}


def centers(k):
    return np.array([np.mean(np.asarray(o['points'], float), axis=0) for o in det_ir[k]])


def sides(k):
    out = []
    for o in det_ir[k]:
        p = np.asarray(o['points'], float)
        a, b = np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[1])
        out.append((max(a, b), min(a, b)))
    return np.array(out)


def align(c_ref, c, short):
    """c 對到 c_ref：先用最近鄰位移的中位數平移，再用匹配點做仿射；回傳一對一匹配與殘差。"""
    d = np.linalg.norm(c[:, None] - c_ref[None], axis=2)
    shift = np.median(c - c_ref[d.argmin(1)], axis=0)
    d = np.linalg.norm((c - shift)[:, None] - c_ref[None], axis=2)
    nn = d.argmin(1); ok = d[np.arange(len(c)), nn] < short
    if ok.sum() < 6:
        return None
    X = np.c_[c[ok], np.ones(ok.sum())]; A, *_ = np.linalg.lstsq(X, c_ref[nn[ok]], rcond=None)
    ca = np.c_[c, np.ones(len(c))] @ A
    d = np.linalg.norm(ca[:, None] - c_ref[None], axis=2)
    nn = d.argmin(1); r = d[np.arange(len(c)), nn]
    back = d.argmin(0)  # 參考端的最近鄰，用來確認一對一
    pairs = [(int(nn[j]), j, float(r[j])) for j in range(len(c)) if r[j] < 0.5 * short and back[nn[j]] == j]
    return pairs, float(np.linalg.norm(shift))


groups = collections.defaultdict(list)
for k in frames:
    groups[len(det_ir[k])].append(k)
summary = {}
for n_mod, ks in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:6]:
    if len(ks) < 3:
        continue
    ref = ks[0]; c_ref = centers(ref); sd = sides(ref); short = float(np.median(sd[:, 1])); long_ = float(np.median(sd[:, 0]))
    tracks = collections.defaultdict(list); resid, match_rate, shifts = [], [], []
    for i in range(len(c_ref)):
        tracks[i].append((ref, i))
    for k in ks[1:]:
        res = align(c_ref, centers(k), short)
        if res is None:
            match_rate.append(0.0); continue
        pairs, sh = res; shifts.append(sh)
        match_rate.append(len(pairs) / len(c_ref))
        for i, j, r in pairs:
            tracks[i].append((k, j)); resid.append(r)
    mixed = all_hot = any_hot = 0; stds = []
    for i, obs in tracks.items():
        if len(obs) < 3:
            continue
        labels = [v10[k][j]['label'] == 'hotspot' for k, j in obs]
        scores = [cnn[k].get(j, 0.0) for k, j in obs]
        any_hot += any(labels); all_hot += all(labels); mixed += any(labels) and not all(labels)
        stds.append(statistics.pstdev(scores))
    long_tracks = sum(len(v) >= 3 for v in tracks.values())
    summary[str(n_mod)] = {
        'frames': len(ks), 'module_px_long_short': [round(long_, 1), round(short, 1)],
        'match_rate_median': round(statistics.median(match_rate), 3) if match_rate else None,
        'global_shift_px_median': round(statistics.median(shifts), 1) if shifts else None,
        'residual_px_median_p90': [round(float(np.median(resid)), 2), round(float(np.percentile(resid, 90)), 2)] if resid else None,
        'residual_over_short_side_median': round(float(np.median(resid)) / short, 3) if resid else None,
        'tracks_seen_in_3plus_frames': long_tracks, 'tracks_any_hotspot': any_hot, 'tracks_all_hotspot': all_hot,
        'tracks_mixed_hotspot': mixed, 'cnn_std_within_track_median': round(statistics.median(stds), 4) if stds else None}
print(json.dumps(summary, ensure_ascii=False, indent=1))
