"""Old recipe with the paired slots drawn half hotspot / half normal from the 6,077 pool (refined vs pre-refinement),
plus a label-free segment-0 check of the dark-panel signature. Registered in docs/spec/oldrecipe-scale.md before running.

The 102 official base slots and the 20 official extra slots are drawn from the same random streams as the earlier
old-recipe tables, so they are identical step by step; only the 6 paired slots change (3 hotspot + 3 normal, uniform
within each class, with replacement). Offline: no model replacement, no upload.
"""
import argparse, json, math, os, random, re, shutil, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lcond_scale_cls import ROOT, STORE, PRIOR, SCALE, TRAINER, N0, NF, NE, VIEWS, STEPS, EPOCHS, need, read, enc, sha, dg, excl, lines
from lcond_scale_cls import AREA as FULL_AREA
import lcond_oldrecipe as old

AREA = STORE/'solar_oldrecipe_half_v1'
ARMS = {'old_full_half_source': ('full_half', 'full', 'source'), 'old_full_half_approved': ('full_half', 'full', 'approved')}
ORDER = [(a, s) for s in (0, 1, 2) for a in ARMS]
HALF = 3                      # paired hotspots per batch (and the same number of paired normals)
DARK_CUT = -18.0              # dark signature: rel_p95 at or below the 75 dark G04 normals' upper quartile (measured before registration)
WMI = '452eef38a3e920de4e7ede39816f7cddad4a00a4d654c4cb3008c15769939eb8'


def build_half_tables(labels, n0, full, seed, steps=STEPS, base=old.BASE, var=old.VAR, half=HALF):
    need(len(labels) >= n0 + full and 2 * half <= var, 'bad geometry')
    w = [old.WEIGHT if l == 'hotspot' else 1 for l in labels]; off = list(range(n0)); offc = []; c = 0
    for i in off:
        c += w[i]; offc.append(c)
    hot = [i for i in range(n0, n0 + full) if labels[i] == 'hotspot']; nor = [i for i in range(n0, n0 + full) if labels[i] != 'hotspot']
    ra, rb, rh, rn = (random.Random(f'oldrecipe-v1/{seed}/{k}') for k in ('official-base', 'official-extra', 'paired-half-hot', 'paired-half-normal'))
    out = []
    for _ in range(steps):
        a = ra.choices(off, cum_weights=offc, k=base); b = rb.choices(off, cum_weights=offc, k=var)
        out.append(a + rh.choices(hot, k=half) + rn.choices(nor, k=half) + b[2 * half:])
    return out


def prepare():
    import numpy as np
    need(not AREA.exists() and shutil.disk_usage(ROOT).free > 2 * 2**30, 'output exists or data disk too full')
    op = read(old.AREA/'prepared.json'); need(dg(old.AREA/'tables.npz') == op['tables_sha256'], 'old-recipe tables changed')
    labels = [t['label'] for t in lines(SCALE/'training_index.jsonl')]; arrays = {}
    with np.load(old.AREA/'tables.npz', allow_pickle=False) as z:
        for s in range(3):
            t = np.asarray(build_half_tables(labels, N0, NF, s), np.int32); ref = z[f'full_low_seed{s}']
            need(t.shape == ref.shape and np.array_equal(t[:, :old.BASE], ref[:, :old.BASE]) and np.array_equal(t[:, old.BASE + 2 * HALF:], ref[:, old.BASE + 2 * HALF:]), 'official slots differ from the earlier old-recipe tables')
            pair = t[:, old.BASE:old.BASE + 2 * HALF]; lab = np.array([l == 'hotspot' for l in labels])
            need(pair.min() >= N0 and np.all(lab[pair].sum(1) == HALF), 'paired slots are not half hotspot'); arrays[f'full_half_seed{s}'] = t
    AREA.mkdir()
    excl(AREA/'trial-release.json', {'basis': ['已取得授權：自行決定處理方式', 'standing rule: experiment decisions go through review'], 'scope': 'offline training, held-out and label-free segment-0 evaluation only',
                                     'not_granted': ['replacing the current classifier', 'upload']})
    with (AREA/'tables.npz').open('xb') as f:
        np.savez_compressed(f, **arrays)
    stats = {}
    for k, a in arrays.items():
        c = np.bincount(a.ravel(), minlength=len(labels)); p = np.arange(N0, N0 + NF); lab = np.array([labels[i] == 'hotspot' for i in p])
        stats[k] = {'paired_hot_drawn': int((c[p[lab]] > 0).sum()), 'paired_normal_drawn': int((c[p[~lab]] > 0).sum()), 'paired_share': float((a >= N0).mean())}
    excl(AREA/'prepared.json', {'tables_sha256': dg(AREA/'tables.npz'), 'table_hashes': {k: sha(v.tobytes()) for k, v in arrays.items()}, 'stats': stats,
                                'files': {'trial-release.json': dg(AREA/'trial-release.json')}, 'full_prepared': op['full_prepared'], 'small_prepared': op['small_prepared']})
    print(json.dumps(stats))


def child_run(arm, seed):
    import lcond_oldrecipe_run as runner
    runner.AREA = AREA; runner.ARMS = ARMS          # same unchanged runner; only the table area and the two arms differ
    runner.run(arm, seed)


def env():
    return os.environ | {'HF_HOME': str(ROOT/'cache/hf'), 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TORCH_HOME': str(ROOT/'cache/torch'),
                         'HF_HUB_DISABLE_TELEMETRY': '1', 'TEMP': str(ROOT/'cache/tmp'), 'TMP': str(ROOT/'cache/tmp'), 'PYTHONIOENCODING': 'utf-8'}


def state(status, **kw):
    p = AREA/('state_' + str(os.getpid()) + '.tmp'); p.write_bytes(enc({'status': status, 'updated': time.time(), **kw})); os.replace(p, AREA/'state.json')


def others_running():
    q = ("@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -match 'lcond_(oldrecipe|scale)_run\\.py|lcond_\\w+\\.py.*--(worker|child)' -and $_.ProcessId -ne %d }).Count" % os.getpid())
    return int(subprocess.check_output(['powershell', '-NoProfile', '-Command', q], text=True, timeout=30).strip())


def launch():
    rel = read(HERE/'bundle.json'); need(all(dg(HERE/n) == h for n, h in rel.items()), 'release differs')
    need((AREA/'prepared.json').is_file() and not (AREA/'state.json').exists() and dg(TRAINER/'wmi_start.ps1') == WMI and others_running() == 0, 'not prepared, already launched, or another trial running')
    excl(AREA/'launch.json', {'release': dg(HERE/'bundle.json')}); state('launching')
    q = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(TRAINER/'wmi_start.ps1'), '-Script', str(HERE/'run_half.ps1'), '-Log', str(AREA/'worker.log')], capture_output=True, timeout=60)
    m = re.fullmatch(r'wmi create 0 pid ([1-9]\d*)', q.stdout.decode(errors='replace').strip()); need(q.returncode == 0 and m is not None, 'WMI launch not confirmed; inspect before any relaunch')
    excl(AREA/'launched.json', {'pid': int(m.group(1))}); until = time.monotonic() + 180
    while time.monotonic() < until and read(AREA/'state.json')['status'] not in ('training', 'trained', 'failed'):
        time.sleep(3)
    print(json.dumps(read(AREA/'state.json')), flush=True)


def verify_run(arm, seed):
    d = AREA/f'{arm}_s{seed}'; o = read(d/'observed.json'); f = read(d/'first.json')
    need(o['verified'] and not o['no_feat'] and o['arm'] == arm and o['seed'] == seed and o['steps'] == STEPS and o['loss_calls_checked'] == STEPS and o['init_equals_earlier_trials']
         and o['runner_sha'] == dg(HERE/'lcond_oldrecipe_run.py') and o['prepared_sha'] == dg(AREA/'prepared.json') and o['logits_sha'] == dg(d/'last_logits.npy')
         and o['weights_sha'] == dg(d/'last.pt') and f['head_change'] > 0 and o['shared_max'] <= 512 * 2**20, 'run failed verification: ' + d.name)


def worker():
    child = None; arm = seed = None
    try:
        need(read(AREA/'launch.json') == {'release': dg(HERE/'bundle.json')} and others_running() == 0, 'launch inputs changed or another trial running')
        receipts = {}
        for arm, seed in ORDER:
            d = AREA/f'{arm}_s{seed}'; log = AREA/(d.name + '.log'); state('starting', arm=arm, seed=seed, finished=list(receipts)); t0 = time.monotonic(); last = t0; prior = -1
            with log.open('xb') as f:
                child = subprocess.Popen([sys.executable, '-I', '-B', '-X', 'utf8', str(HERE/'lcond_half.py'), '--child', '--arm', arm, '--seed', str(seed)], env=env(), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
                while True:
                    try:
                        rc = child.wait(timeout=12); break
                    except subprocess.TimeoutExpired:
                        pass
                    if (d/'first.json').exists():
                        ep = re.findall(r'^\[ep (\d+)/%d\]' % EPOCHS, log.read_text(encoding='utf-8', errors='replace'), re.M); ep = int(ep[-1]) if ep else 0
                        if ep != prior:
                            prior = ep; last = time.monotonic()
                        need(time.monotonic() - last < 900, 'no new epoch for 15 minutes'); state('training', arm=arm, seed=seed, epochs_logged=ep, finished=list(receipts))
                    else:
                        need(time.monotonic() - t0 < 360, 'no verified first update within 6 minutes')
            child = None; need(rc == 0, f'trainer exit {rc} for {d.name}'); verify_run(arm, seed); receipts[d.name] = dg(d/'observed.json')
        excl(AREA/'trained.json', {'receipts': receipts, 'release': dg(HERE/'bundle.json')}); state('scoring', finished=list(receipts))
        score_heldout(); state('segment0', finished=list(receipts)); score_segment0()
        state('trained', finished=list(receipts), heldout_sha256=dg(AREA/'heldout_result.json'), segment0_sha256=dg(AREA/'segment0_result.json'))
    except BaseException as e:
        if child is not None and child.poll() is None:
            child.terminate(); child.wait(timeout=30)
        state('failed', arm=arm, seed=seed, error=type(e).__name__ + ': ' + str(e)); raise


def _scores(dirs):
    import numpy as np
    from approved_l1_score import rank2
    out = []
    for d in dirs:
        lg = np.load(d/'last_logits.npy', allow_pickle=False).astype('float64'); need(lg.shape == (NE, 3) and np.isfinite(lg).all(), 'logits: ' + d.name); out.append(lg[:, 1] - np.logaddexp(lg[:, 0], lg[:, 2]))
    return out


def score_heldout():
    """Registered: shortcut route supported if the half-paired refined arm puts <= 10 of the 75 dark G04 normals in its segment-0-scale top-130
    and its segment-0-scale track-equal AP is >= the half-paired pre-refinement arm's - 0.02."""
    import numpy as np
    from approved_l1_score import rank2, readout
    exam = [r for r in read(PRIOR/'rows.json') if r['role'] == 'exam']; keys = [f"exam/{r['view']}/{r['id']}" for r in exam]; rec = read(AREA/'trained.json')['receipts']; orec = read(old.AREA/'trained.json')['receipts']
    runs = {'half_source': [AREA/f'old_full_half_source_s{s}' for s in range(3)], 'half_refined': [AREA/f'old_full_half_approved_s{s}' for s in range(3)],
            'old_8to1_source': [old.AREA/f'old_full_low_source_s{s}' for s in range(3)], 'old_8to1_refined': [old.AREA/f'old_full_low_approved_s{s}' for s in range(3)]}
    for name, ds in runs.items():
        for d in ds:
            r = rec if d.parent == AREA else orec; need(dg(d/'observed.json') == r[d.name] and [x['key'] for x in read(d/'val_rows.json')['rows']] == keys, 'run identity: ' + d.name)
    sc = {k: _scores(v) for k, v in runs.items()}; summary = {}; dark = None
    for view in VIEWS:
        ix = [i for i, r in enumerate(exam) if r['group'] == 'G04' and r['view'] == view]; rs = [exam[i] for i in ix]; ids = [r['id'] for r in rs]; y = [int(r['label'] == 'hotspot') for r in rs]; ts = [r['track'] for r in rs]; k = math.ceil(.05 * len(rs))
        tops = {}
        for name in runs:
            tot = list(map(sum, zip(*[rank2(s[ix].tolist()) for s in sc[name]]))); tops[name] = set(sorted(range(len(rs)), key=lambda j: (-tot[j], ids[j]))[:k]); e = readout(tot, y, ts, k)
            summary.setdefault(name, {})[view] = {'top_expected': e['top_expected'], 'ap': e['ap'], 'track_ap': e['track_ap'], 'seed_ap': [readout(s[ix].tolist(), y, ts, k)['ap'] for s in sc[name]]}
        if view == 's61':
            dark = {j for j in tops['old_8to1_refined'] - tops['old_8to1_source'] if not y[j]}; need(len(dark) == 75, 'dark set not reproduced')
            for name in runs:
                summary[name]['s61']['dark75_in_top130'] = len(dark & tops[name])
    supported = summary['half_refined']['s61']['dark75_in_top130'] <= 10 and summary['half_refined']['s61']['track_ap'] >= summary['half_source']['s61']['track_ap'] - 0.02
    excl(AREA/'heldout_result.json', {'shortcut_route_supported': supported, 'summary_g04': summary, 'upload': False}); print(json.dumps({'shortcut_route_supported': supported, 'summary_g04': summary}), flush=True)


def score_segment0():
    """Registered, label-free: segment-0 panels with the dark signature (rel_p95 <= -18). Pile-up if a refined arm's median rank percentile of those panels
    exceeds its pre-refinement pair's by >= 0.25 and >= 20% of them fall in the refined arm's top 5%. Inference with the formal classify_crops.py."""
    import numpy as np, csv
    from approved_l1_score import rank2
    seg = set(read(ROOT/'code_releases/fold208-7c0986985dac/seg0_frames.json')); crops = ROOT/'runs/submit/v5c/crops_ir'
    with (crops/'manifest_IR.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f)]
    keep = [(r['key'], int(r['obj'])) for r in rows if Path(r['key']).stem in seg]; rel = {(r['key'], int(r['obj'])): float(r['rel_p95']) for r in rows if Path(r['key']).stem in seg}
    dark = [kk for kk in keep if rel[kk] <= DARK_CUT]; out = {'segment0_panels': len(keep), 'dark_signature_panels': len(dark), 'arms': {}}
    pairs = {'old_8to1': (old.AREA, 'old_full_low_source', 'old_full_low_approved'), 'half': (AREA, 'old_full_half_source', 'old_full_half_approved')}
    tmp = AREA/'segment0_scores'; tmp.mkdir(exist_ok=True)
    for name, (area, src, ref) in pairs.items():
        for arm in (src, ref):
            per = []
            for s in range(3):
                d = area/f'{arm}_s{s}'; js = tmp/f'{arm}_s{s}.json'
                if not js.exists():
                    rc = subprocess.run([sys.executable, '-B', '-X', 'utf8', str(TRAINER/'src/spkit/classify_crops.py'), '--weights', str(d/'last.pt'), '--crops', str(crops), '--mod', 'IR', '--out', str(js)], capture_output=True, text=True, env=env())
                    need(rc.returncode == 0, 'classify failed: ' + rc.stderr[-300:])
                res = json.loads(js.read_text(encoding='utf-8')); mp = {(k, int(e['obj'])): e['lp_cls'] for k, v in res.items() for e in v}
                per.append([mp[kk][1] - float(np.logaddexp(mp[kk][0], mp[kk][2])) for kk in keep])
            tot = np.array(list(map(sum, zip(*[rank2(p) for p in per])))); pct = tot.argsort().argsort() / max(1, len(keep) - 1); dix = [keep.index(kk) for kk in dark]
            out['arms'][arm] = {'median_rank_pct_dark': round(float(np.median(pct[dix])), 4) if dix else None, 'share_dark_in_top5pct': round(float(np.mean(pct[dix] >= .95)), 4) if dix else None}
        a, b = out['arms'][src], out['arms'][ref]
        out[name + '_pileup'] = bool(dark) and b['median_rank_pct_dark'] - a['median_rank_pct_dark'] >= 0.25 and b['share_dark_in_top5pct'] >= 0.20
    excl(AREA/'segment0_result.json', out); print(json.dumps(out), flush=True)


def wait():
    end = time.monotonic() + 2400
    while time.monotonic() < end:
        s = read(AREA/'state.json')
        if s['status'] in ('trained', 'failed'):
            break
        time.sleep(15)
    print(json.dumps({'state': s}, ensure_ascii=False), flush=True)
    if s['status'] == 'trained':
        print((AREA/'heldout_result.json').read_text(encoding='utf-8'), flush=True); print((AREA/'segment0_result.json').read_text(encoding='utf-8'), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); g = p.add_mutually_exclusive_group(required=True)
    for n in ('prepare', 'launch', 'worker', 'wait', 'child'):
        g.add_argument('--' + n, action='store_true')
    p.add_argument('--arm', choices=sorted(ARMS)); p.add_argument('--seed', type=int); a = p.parse_args()
    if a.child:
        child_run(a.arm, a.seed)
    else:
        {'prepare': prepare, 'launch': launch, 'worker': worker, 'wait': wait}[next(n for n in ('prepare', 'launch', 'worker', 'wait') if getattr(a, n))]()
