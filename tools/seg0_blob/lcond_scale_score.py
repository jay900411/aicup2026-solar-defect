"""Registered readout of the balanced trial: five new arms plus the two old-recipe arms, last-epoch logits on
the unchanged held-out official rows. G04 is in-domain training-flight imagery: this can show whether a data
choice breaks discrimination there; it cannot show a segment-0 benefit.
"""
import json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from approved_l1_score import rank2, readout
from lcond_scale_cls import AREA, PRIOR, NE, VIEWS, ARMS, OLD_ARMS, COMPARISONS, STEPS, verdict, need, read, enc, dg, excl


def load_arm(arm, seed):
    if arm in OLD_ARMS:
        d = PRIOR/f'{OLD_ARMS[arm]}_s{seed}'; rec = read(PRIOR/'trained.json')['receipts'][d.name]
    else:
        d = AREA/f'{arm}_s{seed}'; rec = read(AREA/'trained.json')['receipts'][d.name]
    need(dg(d/'observed.json') == rec, 'observed receipt changed: ' + d.name)
    o = read(d/'observed.json'); need(o['verified'] and o['steps'] == STEPS and o['logits_sha'] == dg(d/'last_logits.npy'), 'unverified run: ' + d.name)
    return d, o


def run():
    import numpy as np
    exam = [r for r in read(PRIOR/'rows.json') if r['role'] == 'exam']; need(len(exam) == NE, 'exam rows changed')  # NE counts both views
    keys = [f"exam/{r['view']}/{r['id']}" for r in exam]
    arms = list(ARMS) + list(OLD_ARMS); scores, probs, proofs = {}, {}, {}
    for arm in arms:
        for s in range(3):
            d, o = load_arm(arm, s); vr = read(d/'val_rows.json')['rows']
            need([r['key'] for r in vr] == keys and all(r['label'] == e['label'] for r, e in zip(vr, exam)), 'score rows not keyed to the exam rows: ' + d.name)
            lg = np.load(d/'last_logits.npy', allow_pickle=False).astype('float64'); need(lg.shape == (NE, 3) and np.isfinite(lg).all(), 'bad logits: ' + d.name)
            scores[arm, s] = lg[:, 1] - np.logaddexp(lg[:, 0], lg[:, 2]); p = np.exp(lg - lg.max(1, keepdims=True)); probs[arm, s] = p / p.sum(1, keepdims=True); proofs[arm, s] = o
    for s in range(3):
        need(len({proofs[a, s]['init_model'] for a in arms}) == 1, 'starting models differ within seed %d' % s)
        need(proofs['small_source', s]['table_sha'] == proofs['small_approved', s]['table_sha'] and proofs['full_source', s]['table_sha'] == proofs['full_approved', s]['table_sha'], 'paired arms used different tables')
        need(len({proofs[a, s]['official_draws_sha'] for a in ARMS}) == 1, 'official draws differ across new arms')
    groups = {}
    for i, r in enumerate(exam):
        groups.setdefault((r['group'], r['view']), []).append(i)
    metrics = {}
    for (flight, view), ix in sorted(groups.items()):
        rs = [exam[i] for i in ix]; y = [int(r['label'] == 'hotspot') for r in rs]; ts = [r['track'] for r in rs]; ids = [r['id'] for r in rs]; k = math.ceil(.05 * len(rs))
        neg = np.array([r['rel_p95'] for r in rs if r['label'] == 'solar_panel']); cut = float(np.quantile(neg, .8)) if len(neg) else None
        bright = np.array([(not t) and cut is not None and r['rel_p95'] >= cut for r, t in zip(rs, y)]); yy = np.array(y, bool); name = f'{flight}/{view}'; metrics[name] = {}
        for arm in arms:
            per = {}; ranks = []; pp = []
            for s in range(3):
                ss = scores[arm, s][ix].tolist(); ranks.append(rank2(ss)); pp.append(probs[arm, s][ix]); per['seed' + str(s)] = readout(ss, y, ts, k)
            total = list(map(sum, zip(*ranks))); top = set(sorted(range(len(rs)), key=lambda j: (-total[j], ids[j]))[:k]); pred = np.stack(pp).mean(0).argmax(1) == 1
            ens = readout(total, y, ts, k)
            ens.update(bright_normals=int(bright.sum()), bright_top=int(sum(bright[j] for j in top)), argmax_tp=int((pred & yy).sum()), argmax_fp=int((pred & ~yy).sum()), argmax_bright_fp=int((pred & bright).sum()))
            per['ensemble'] = ens; metrics[name][arm] = per
    summary = {}
    for arm in arms:
        summary[arm] = {}
        for v in VIEWS:
            m = metrics['G04/' + v][arm]; e = m['ensemble']
            summary[arm][v] = {'ap': e['ap'], 'seed_ap': [m['seed' + str(s)]['ap'] for s in range(3)], 'track_ap': e['track_ap'], 'top_expected': e['top_expected'],
                               'top_range': e['top_range'], 'bright_top': e['bright_top'], 'argmax_tp': e['argmax_tp'], 'argmax_fp': e['argmax_fp']}
    verdicts = {cid: {'x': x, 'y': y, 'verdict': verdict(summary[x], summary[y])} for cid, x, y in COMPARISONS}
    candidates = [a for a in ARMS if a != 'dose0' and verdict(summary[a], summary['dose0'])[0] == 'beats' and verdict(summary[a], summary['old_small_source'])[0] == 'beats']
    result = {'g04_note': 'in-domain training flight; can show breakage, cannot show a segment-0 benefit', 'summary_g04': summary, 'verdicts': verdicts,
              'next_step_candidates': candidates, 'metrics': metrics, 'trained': dg(AREA/'trained.json'), 'upload': False}
    excl(AREA/'classification_result.json', result)
    print(json.dumps({'summary_g04': summary, 'verdicts': {k: [v['x'], v['y'], v['verdict'][0]] for k, v in verdicts.items()}, 'next_step_candidates': candidates,
                      'result_sha256': dg(AREA/'classification_result.json')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    run()
