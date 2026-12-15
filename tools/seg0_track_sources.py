# 用法：經 stdin 串在 tools/seg0_tracks.py 後面送到 5090 執行（沿用它的 align、centers、groups 等定義），唯讀。
# 段 0 同取景的「同一片模組」：被判熱點的影格比例分布，以及熱點來自哪一層（v5c CNN≥0.05、v9a、v9b、VLM 帶 v9d），
# 和 CNN、VLM 分數在同一片模組上的離散程度。只用測試影像推論與我們自己的預測，不讀任何標註。
v5c = load(ROOT/'runs/submit/v5c/submission.json')
vlm = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']


def source(k, j):
    if v10[k][j]['label'] != 'hotspot':
        return None
    if v5c[k][j]['label'] == 'hotspot':
        return 'cnn>=0.05'
    s = cnn[k].get(j, 0.0)
    return 'v9a' if s >= 0.01 else 'v9b' if s >= 0.001 else 'vlm_v9d'


report = {}
for n_mod, ks in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:4]:
    ref = ks[0]; c_ref = centers(ref); short = float(np.median(sides(ref)[:, 1]))
    tracks = collections.defaultdict(list)
    for i in range(len(c_ref)):
        tracks[i].append((ref, i))
    for k in ks[1:]:
        res = align(c_ref, centers(k), short)
        if res is None:
            continue
        for i, j, r in res[0]:
            tracks[i].append((k, j))
    frac_hist = collections.Counter(); src_by_frac = collections.defaultdict(collections.Counter); hot_tracks = []
    for i, obs in tracks.items():
        n = len(obs); srcs = [source(k, j) for k, j in obs]; h = sum(s is not None for s in srcs)
        if n < 3:
            continue
        frac = h / n
        bucket = '0' if h == 0 else '<10%' if frac < 0.1 else '10-30%' if frac < 0.3 else '30-60%' if frac < 0.6 else '60-99%' if frac < 1 else '100%'
        frac_hist[bucket] += 1
        for s in srcs:
            if s:
                src_by_frac[bucket][s] += 1
        if h:
            cs = [cnn[k].get(j, 0.0) for k, j in obs]; vs = [vlm[k][j] for k, j in obs]
            hot_tracks.append({'frac': round(frac, 2), 'cnn_min_med_max': [round(min(cs), 4), round(statistics.median(cs), 4), round(max(cs), 4)],
                               'vlm_min_med_max': [round(min(vs), 3), round(statistics.median(vs), 3), round(max(vs), 3)]})
    hot_tracks.sort(key=lambda t: -t['frac'])
    report[str(n_mod)] = {'frames': len(ks), 'tracks': len(tracks), 'hot_frame_fraction_hist': dict(frac_hist),
                          'hot_labels_by_source_and_fraction': {b: dict(c) for b, c in src_by_frac.items()},
                          'top10_tracks': hot_tracks[:10], 'bottom5_tracks': hot_tracks[-5:]}
print(json.dumps(report, ensure_ascii=False, indent=1))
