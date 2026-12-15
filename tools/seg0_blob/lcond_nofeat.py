"""Follow-up to the old-recipe trial: drop the four scalar inputs (--no-feat) in the 6,077 ~4.7% pre-refinement vs refined pair.

Refined rows inherit scalar features computed from their pre-refinement images, so only the refined arm has pixels and
features that disagree. Registered in docs/spec/oldrecipe-scale.md before running. Offline; no model replacement, no upload.
"""
import argparse, json, math, os, re, shutil, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lcond_scale_cls import ROOT, TRAINER, PRIOR, NE, VIEWS, STEPS, EPOCHS, need, read, enc, dg, excl
from lcond_oldrecipe import AREA as WITH_FEAT, BASE, VAR
from lcond_oldrecipe_run import NOFEAT_AREA as AREA

PAIR = ('old_full_low_source', 'old_full_low_approved')
ORDER = [(a, s) for s in (0, 1, 2) for a in PAIR]
WMI = '452eef38a3e920de4e7ede39816f7cddad4a00a4d654c4cb3008c15769939eb8'


def gap_closes(src, ref, margin_top=4, margin_track=0.02):
    """Registered: the refined arm without scalar inputs is within 4 top-130 hits and 0.02 track-equal AP of its pre-refinement pair at segment-0 scale."""
    return ref['s61']['top_expected'] >= src['s61']['top_expected'] - margin_top and ref['s61']['track_ap'] >= src['s61']['track_ap'] - margin_track


def env():
    return os.environ | {'HF_HOME': str(ROOT/'cache/hf'), 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TORCH_HOME': str(ROOT/'cache/torch'),
                         'HF_HUB_DISABLE_TELEMETRY': '1', 'TEMP': str(ROOT/'cache/tmp'), 'TMP': str(ROOT/'cache/tmp'), 'PYTHONIOENCODING': 'utf-8'}


def state(status, **kw):
    p = AREA/('state_' + str(os.getpid()) + '.tmp'); p.write_bytes(enc({'status': status, 'updated': time.time(), **kw})); os.replace(p, AREA/'state.json')


def verify_run(arm, seed):
    d = AREA/f'{arm}_s{seed}'; o = read(d/'observed.json'); f = read(d/'first.json')
    need(o['verified'] and o['no_feat'] is True and o['arm'] == arm and o['seed'] == seed and o['steps'] == STEPS and o['batch'] == BASE + VAR and o['loss_calls_checked'] == STEPS
         and o['init_equals_earlier_trials'] and o['runner_sha'] == dg(HERE/'lcond_oldrecipe_run.py') and o['prepared_sha'] == dg(WITH_FEAT/'prepared.json')
         and o['logits_sha'] == dg(d/'last_logits.npy') and o['weights_sha'] == dg(d/'last.pt') and f['head_change'] > 0 and o['shared_max'] <= 512 * 2**20, 'run failed verification: ' + d.name)


def others_running():
    q = ("@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -match 'lcond_(oldrecipe|scale)_run\\.py|lcond_(oldrecipe|scale)_job\\.py.*--worker|lcond_nofeat\\.py.*--worker' -and $_.ProcessId -ne %d }).Count" % os.getpid())
    return int(subprocess.check_output(['powershell', '-NoProfile', '-Command', q], text=True, timeout=30).strip())


def launch():
    rel = read(HERE/'bundle.json'); need(all(dg(HERE/n) == h for n, h in rel.items()), 'release differs')
    need(not AREA.exists() and dg(TRAINER/'wmi_start.ps1') == WMI and others_running() == 0 and shutil.disk_usage(ROOT).free > 2 * 2**30, 'already launched, another trial running, or disk too full')
    AREA.mkdir(); excl(AREA/'launch.json', {'release': dg(HERE/'bundle.json')}); state('launching')
    q = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(TRAINER/'wmi_start.ps1'), '-Script', str(HERE/'run_nofeat.ps1'), '-Log', str(AREA/'worker.log')], capture_output=True, timeout=60)
    m = re.fullmatch(r'wmi create 0 pid ([1-9]\d*)', q.stdout.decode(errors='replace').strip()); need(q.returncode == 0 and m is not None, 'WMI launch not confirmed; inspect before any relaunch')
    excl(AREA/'launched.json', {'pid': int(m.group(1))}); until = time.monotonic() + 180
    while time.monotonic() < until and read(AREA/'state.json')['status'] not in ('training', 'trained', 'failed'):
        time.sleep(3)
    print(json.dumps(read(AREA/'state.json')), flush=True)


def worker():
    child = None; arm = seed = None
    try:
        need(read(AREA/'launch.json') == {'release': dg(HERE/'bundle.json')} and others_running() == 0, 'launch inputs changed or another trial running')
        receipts = {}
        for arm, seed in ORDER:
            d = AREA/f'{arm}_s{seed}'; log = AREA/(d.name + '.log'); state('starting', arm=arm, seed=seed, finished=list(receipts)); t0 = time.monotonic(); last = t0; prior = -1
            with log.open('xb') as f:
                child = subprocess.Popen([sys.executable, '-I', '-B', '-X', 'utf8', str(HERE/'lcond_oldrecipe_run.py'), '--arm', arm, '--seed', str(seed), '--no-feat'], env=env(), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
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
        score(); state('trained', finished=list(receipts), result_sha256=dg(AREA/'classification_result.json'))
    except BaseException as e:
        if child is not None and child.poll() is None:
            child.terminate(); child.wait(timeout=30)
        state('failed', arm=arm, seed=seed, error=type(e).__name__ + ': ' + str(e)); raise


def score():
    import numpy as np
    from approved_l1_score import rank2, readout
    exam = [r for r in read(PRIOR/'rows.json') if r['role'] == 'exam']; need(len(exam) == NE, 'exam rows changed'); keys = [f"exam/{r['view']}/{r['id']}" for r in exam]
    rec_nf = read(AREA/'trained.json')['receipts']; rec_wf = read(WITH_FEAT/'trained.json')['receipts']; runs = {}
    for a in PAIR:
        runs[a + '_nofeat'] = [(AREA/f'{a}_s{s}', rec_nf) for s in range(3)]; runs[a + '_with_features'] = [(WITH_FEAT/f'{a}_s{s}', rec_wf) for s in range(3)]
    scores = {}
    for name, ds in runs.items():
        for s, (d, rec) in enumerate(ds):
            need(dg(d/'observed.json') == rec[d.name] and read(d/'observed.json')['verified'], 'receipt: ' + d.name)
            need([r['key'] for r in read(d/'val_rows.json')['rows']] == keys, 'rows: ' + d.name)
            lg = np.load(d/'last_logits.npy', allow_pickle=False).astype('float64'); need(lg.shape == (NE, 3) and np.isfinite(lg).all(), 'logits: ' + d.name)
            scores[name, s] = lg[:, 1] - np.logaddexp(lg[:, 0], lg[:, 2])
    summary = {}; tops = {}
    for view in VIEWS:
        ix = [i for i, r in enumerate(exam) if r['group'] == 'G04' and r['view'] == view]; rs = [exam[i] for i in ix]; ids = [r['id'] for r in rs]
        y = [int(r['label'] == 'hotspot') for r in rs]; ts = [r['track'] for r in rs]; k = math.ceil(.05 * len(rs))
        neg = np.array([r['rel_p95'] for r in rs if r['label'] == 'solar_panel']); cut = float(np.quantile(neg, .8)); bright = [(not t) and r['rel_p95'] >= cut for r, t in zip(rs, y)]
        for name in runs:
            ranks = [rank2(scores[name, s][ix].tolist()) for s in range(3)]; total = list(map(sum, zip(*ranks))); top = sorted(range(len(rs)), key=lambda j: (-total[j], ids[j]))[:k]
            e = readout(total, y, ts, k); tops[name, view] = set(top)
            summary.setdefault(name, {})[view] = {'top_expected': e['top_expected'], 'ap': e['ap'], 'track_ap': e['track_ap'], 'bright_top': int(sum(bright[j] for j in top)),
                                                  'seed_ap': [readout(scores[name, s][ix].tolist(), y, ts, k)['ap'] for s in range(3)]}
        if view == 's61':
            dark = {j for j in tops['old_full_low_approved_with_features', view] - tops['old_full_low_source_with_features', view] if not y[j]}
            dark_in_nofeat_ref = len(dark & tops['old_full_low_approved_nofeat', view])
    closes = gap_closes(summary['old_full_low_source_nofeat'], summary['old_full_low_approved_nofeat'])
    result = {'gap_closes_without_scalar_inputs': closes, 'summary_g04': summary, 'dark_normals_from_with_feature_run': len(dark), 'of_which_in_nofeat_refined_top130': dark_in_nofeat_ref,
              'trained': dg(AREA/'trained.json'), 'upload': False}
    excl(AREA/'classification_result.json', result); print(json.dumps(result, ensure_ascii=False), flush=True)


def wait():
    end = time.monotonic() + 1800
    while time.monotonic() < end:
        s = read(AREA/'state.json')
        if s['status'] in ('trained', 'failed'):
            break
        time.sleep(15)
    print(json.dumps({'state': s}, ensure_ascii=False), flush=True)
    if s['status'] == 'trained':
        print((AREA/'classification_result.json').read_text(encoding='utf-8'), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); g = p.add_mutually_exclusive_group(required=True)
    for n in ('launch', 'worker', 'wait'):
        g.add_argument('--' + n, action='store_true')
    a = p.parse_args(); {'launch': launch, 'worker': worker, 'wait': wait}[next(n for n in ('launch', 'worker', 'wait') if getattr(a, n))]()
