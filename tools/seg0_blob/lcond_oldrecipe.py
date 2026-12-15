"""Old-recipe synthetic-dose trial (docs/spec/oldrecipe-scale.md).

Old recipe = trainer's hotspot sampling weight 8 and class-loss weight 8. Each batch of 128 has 102 official
slots that are identical across arms and 26 variable slots; arms differ only in what the variable slots hold.
Offline held-out evaluation only: no model replacement, no upload.
"""
import json, math, random, shutil, sys
from collections import Counter
from pathlib import Path
from lcond_scale_cls import (ROOT, STORE, PRIOR, SCALE, TRAINER, GEN, N0, NS, NF, NE, VIEWS, STEPS, EPOCHS, SPE,
                             AREA as FULL_AREA, need, enc, sha, dg, read, lines, excl)

AREA = STORE/'solar_oldrecipe_scale_v1'
BASE, VAR, LOW = 102, 26, 6          # official slots, variable slots, paired slots in the low-share arms (6/128 = 4.7%; 26/128 = 20.3%)
WEIGHT = 8
TABLES = ('zero', 'small_low', 'full_low', 'full_high')
# trial arm -> (table type, dataset pool, images)
ARMS = {'old_zero': ('zero', 'small', 'source'), 'old_small224': ('small_low', 'small', 'source'),
        'old_full_low_source': ('full_low', 'full', 'source'), 'old_full_low_approved': ('full_low', 'full', 'approved'),
        'old_full_high_source': ('full_high', 'full', 'source'), 'old_full_high_approved': ('full_high', 'full', 'approved')}
ORDER = [(a, s) for s in (0, 1, 2) for a in ARMS]
SYNTH = ('old_full_low_source', 'old_full_low_approved', 'old_full_high_source', 'old_full_high_approved')


def build_tables(labels, n0, small, full, seed, steps=STEPS, base=BASE, var=VAR, low=LOW):
    """labels: per training position (official 0..n0-1, then the paired pool). Returns {table type: steps x (base+var) positions}."""
    need(len(labels) >= n0 + full and small <= full and 0 < low <= var, 'bad table geometry')
    w = [WEIGHT if l == 'hotspot' else 1 for l in labels]
    def cum(lo, hi):
        out, c = [], 0
        for i in range(lo, hi):
            c += w[i]; out.append(c)
        return list(range(lo, hi)), out
    off, offc = cum(0, n0); sp, spc = cum(n0, n0 + small); fp, fpc = cum(n0, n0 + full)
    ra, rb, rs, rf = (random.Random(f'oldrecipe-v1/{seed}/{k}') for k in ('official-base', 'official-extra', 'paired-small', 'paired-full'))
    t = {k: [] for k in TABLES}
    for _ in range(steps):
        a = ra.choices(off, cum_weights=offc, k=base); b = rb.choices(off, cum_weights=offc, k=var)
        s = rs.choices(sp, cum_weights=spc, k=low); f = rf.choices(fp, cum_weights=fpc, k=var)
        t['zero'].append(a + b); t['small_low'].append(a + s + b[low:]); t['full_low'].append(a + f[:low] + b[low:]); t['full_high'].append(a + f)
    return t


def noninferior(x, y, margin_top=4, margin_bright=2, margin_ap=0.02):
    """Registered: x not worse than the 0% anchor y on both views."""
    checks = {v: {'track_ap': x[v]['track_ap'] >= y[v]['track_ap'] - margin_ap, 'ap': x[v]['ap'] >= y[v]['ap'] - margin_ap,
                  'top': x[v]['top_expected'] >= y[v]['top_expected'] - margin_top, 'bright': x[v]['bright_top'] <= y[v]['bright_top'] + margin_bright} for v in VIEWS}
    return all(all(c.values()) for c in checks.values()), checks


def control_reproduced(c):
    """Registered gate: the 224 positive control must land near the old result (128/130, AP .976 / native .931)."""
    return c['s61']['ap'] >= 0.95 and c['s61']['top_expected'] >= 124 and c['native']['ap'] >= 0.90


def prepare():
    import numpy as np
    need(not AREA.exists() and shutil.disk_usage(ROOT).free > 4 * 2**30, 'output exists or data disk too full')
    fr = read(FULL_AREA/'prepared.json'); pr = read(PRIOR/'prepared.json')
    for name, h in fr['catalog'].items():
        for f, v in h.items():
            need(dg(FULL_AREA/name/f) == v, 'full dataset changed: ' + name)
    for name in ('source_native', 'source_s61'):
        for f, v in pr['catalog'][name].items():
            need(dg(PRIOR/name/f) == v, 'small dataset changed: ' + name)
    tidx = lines(SCALE/'training_index.jsonl'); labels = [t['label'] for t in tidx]; need(len(labels) == N0 + NF, 'training index changed')
    AREA.mkdir()
    excl(AREA/'trial-release.json', {'basis': ['已取得授權：先小量試跑', 'standing rule: experiment decisions go through review', 'review: an offline held-out trial of the same kind needs no new approval'],
                                     'scope': 'offline training and held-out evaluation only', 'not_granted': ['replacing the current classifier', 'upload'],
                                     'full_prepared_sha256': dg(FULL_AREA/'prepared.json'), 'small_prepared_sha256': dg(PRIOR/'prepared.json')})
    arrays = {}; stats = {}; hot = np.array([l == 'hotspot' for l in labels]); pair = np.arange(len(labels)) >= N0
    for s in range(3):
        t = build_tables(labels, N0, NS, NF, s)
        for k in TABLES:
            a = np.asarray(t[k], np.int32); need(a.shape == (STEPS, BASE + VAR), 'table shape'); arrays[f'{k}_seed{s}'] = a
            c = np.bincount(a.ravel(), minlength=len(labels)); end = N0 + (NS if k == 'small_low' else NF)
            hp = np.arange(N0, end)[hot[N0:end]]; npool = np.arange(N0, end)[~hot[N0:end]]
            st = {'paired_share': float(pair[a].mean()), 'hot_share': float(hot[a].mean()),
                  'official_hot_views_mean': float(c[:N0][hot[:N0]].mean()), 'official_normal_views_mean': float(c[:N0][~hot[:N0]].mean())}
            if k != 'zero':
                st.update(pool=int(end - N0), paired_hot_drawn=int((c[hp] > 0).sum()), paired_hot_total=int(len(hp)), paired_normal_drawn=int((c[npool] > 0).sum()),
                          paired_normal_total=int(len(npool)), paired_normal_never_drawn=int((c[npool] == 0).sum()))
            else:
                need(not pair[a].any(), 'zero arm draws a paired row')
            stats[f'{k}_seed{s}'] = st
        need(all(np.array_equal(arrays[f'{k}_seed{s}'][:, :BASE], arrays[f'zero_seed{s}'][:, :BASE]) for k in TABLES), 'official slots differ across arms')
    with (AREA/'tables.npz').open('xb') as f:
        np.savez_compressed(f, **arrays)
    with np.load(AREA/'tables.npz', allow_pickle=False) as z:
        need(set(z.files) == set(arrays) and all(np.array_equal(z[k], v) for k, v in arrays.items()), 'stored tables changed')
    rep = {'tables_sha256': dg(AREA/'tables.npz'), 'table_hashes': {k: sha(v.tobytes()) for k, v in arrays.items()}, 'stats': stats,
           'files': {'trial-release.json': dg(AREA/'trial-release.json')}, 'full_prepared': dg(FULL_AREA/'prepared.json'), 'small_prepared': dg(PRIOR/'prepared.json')}
    excl(AREA/'prepared.json', rep)
    print(json.dumps({'stats_seed0': {k: v for k, v in stats.items() if k.endswith('seed0')}}, ensure_ascii=False))


def score():
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from approved_l1_score import rank2, readout
    exam = [r for r in read(PRIOR/'rows.json') if r['role'] == 'exam']; need(len(exam) == NE, 'exam rows changed')
    keys = [f"exam/{r['view']}/{r['id']}" for r in exam]; trained = read(AREA/'trained.json')
    runs = {a: [AREA/f'{a}_s{s}' for s in range(3)] for a in ARMS}; runs['previous_old_small_source'] = [PRIOR/f'source_s{s}' for s in range(3)]
    prev = read(PRIOR/'trained.json')['receipts']; scores, probs, proofs = {}, {}, {}
    for arm, ds in runs.items():
        for s, d in enumerate(ds):
            rec = prev[d.name] if arm.startswith('previous') else trained['receipts'][d.name]
            need(dg(d/'observed.json') == rec, 'receipt changed: ' + d.name); o = read(d/'observed.json')
            need(o['verified'] and o['steps'] == STEPS and o['logits_sha'] == dg(d/'last_logits.npy'), 'unverified: ' + d.name)
            vr = read(d/'val_rows.json')['rows']; need([r['key'] for r in vr] == keys, 'rows not keyed: ' + d.name)
            lg = np.load(d/'last_logits.npy', allow_pickle=False).astype('float64'); need(lg.shape == (NE, 3) and np.isfinite(lg).all(), 'bad logits')
            scores[arm, s] = lg[:, 1] - np.logaddexp(lg[:, 0], lg[:, 2]); p = np.exp(lg - lg.max(1, keepdims=True)); probs[arm, s] = p / p.sum(1, keepdims=True); proofs[arm, s] = o
    for s in range(3):
        need(len({proofs[a, s]['init_model'] for a in runs}) == 1, 'starting models differ')
        need(len({proofs[a, s]['official_base_sha'] for a in ARMS}) == 1, 'official slots differ across arms')
    groups = {}
    for i, r in enumerate(exam):
        groups.setdefault((r['group'], r['view']), []).append(i)
    metrics = {}; tracks = {}
    for (flight, view), ix in sorted(groups.items()):
        rs = [exam[i] for i in ix]; y = [int(r['label'] == 'hotspot') for r in rs]; ts = [r['track'] for r in rs]; ids = [r['id'] for r in rs]; k = math.ceil(.05 * len(rs))
        neg = np.array([r['rel_p95'] for r in rs if r['label'] == 'solar_panel']); cut = float(np.quantile(neg, .8)) if len(neg) else None
        bright = np.array([(not t) and cut is not None and r['rel_p95'] >= cut for r, t in zip(rs, y)]); yy = np.array(y, bool); name = f'{flight}/{view}'; metrics[name] = {}
        sizes = Counter(t for t, h in zip(ts, y) if h); order_t = [t for t, _ in sizes.most_common()]
        for arm in runs:
            per = {}; ranks = []; pp = []
            for s in range(3):
                ss = scores[arm, s][ix].tolist(); ranks.append(rank2(ss)); pp.append(probs[arm, s][ix]); per['seed' + str(s)] = readout(ss, y, ts, k)
            total = list(map(sum, zip(*ranks))); top = sorted(range(len(rs)), key=lambda j: (-total[j], ids[j]))[:k]; pred = np.stack(pp).mean(0).argmax(1) == 1
            e = readout(total, y, ts, k); hits = Counter(ts[j] for j in top if y[j])
            e.update(bright_normals=int(bright.sum()), bright_top=int(sum(bright[j] for j in top)), argmax_tp=int((pred & yy).sum()), argmax_fp=int((pred & ~yy).sum()),
                     track_hits=[hits.get(t, 0) for t in order_t], tracks_hit=sum(1 for t in order_t if hits.get(t, 0)))
            per['ensemble'] = e; metrics[name][arm] = per
        tracks[name] = [sizes[t] for t in order_t]
    summary = {a: {v: {'ap': metrics['G04/' + v][a]['ensemble']['ap'], 'seed_ap': [metrics['G04/' + v][a]['seed' + str(s)]['ap'] for s in range(3)],
                       'track_ap': metrics['G04/' + v][a]['ensemble']['track_ap'], 'top_expected': metrics['G04/' + v][a]['ensemble']['top_expected'],
                       'bright_top': metrics['G04/' + v][a]['ensemble']['bright_top'], 'track_hits': metrics['G04/' + v][a]['ensemble']['track_hits'],
                       'tracks_hit': metrics['G04/' + v][a]['ensemble']['tracks_hit']} for v in VIEWS} for a in runs}
    gate = control_reproduced(summary['old_small224'])
    nonin = {a: noninferior(summary[a], summary['old_zero']) for a in SYNTH + ('old_small224',)}
    proposal = [a for a in SYNTH if gate and nonin[a][0]]
    coverage = {a: {s: {'paired_rows_drawn': proofs[a, s]['paired_rows_drawn'], 'paired_draws': proofs[a, s]['paired_draws']} for s in range(3)} for a in ARMS}
    result = {'g04_note': 'in-domain training flight without dark-frame hotspots; can show breakage, cannot show the intended segment-0 benefit', 'control_reproduced': gate,
              'summary_g04': summary, 'g04_track_sizes': {v: tracks['G04/' + v] for v in VIEWS}, 'noninferior_vs_zero': nonin, 'measurement_proposal_candidates': proposal,
              'coverage': coverage, 'metrics': metrics, 'trained': dg(AREA/'trained.json'), 'upload': False}
    excl(AREA/'classification_result.json', result)
    print(json.dumps({'control_reproduced': gate, 'summary_g04': summary, 'noninferior_vs_zero': {a: v[0] for a, v in nonin.items()}, 'measurement_proposal_candidates': proposal,
                      'result_sha256': dg(AREA/'classification_result.json')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    need(sys.argv[1:] in (['--prepare'], ['--score']), 'usage: --prepare | --score')
    prepare() if sys.argv[1] == '--prepare' else score()
