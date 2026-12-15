"""Pack, prepare, launch, worker, watch for the registered balanced trial.

Launch uses the project's WMI helper with a per-process `-ExecutionPolicy Bypass` (docs/ops/remote-5090.md);
it does not change the host policy. The worker runs the 15 runs serially, skips runs that already verified,
refuses partial ones, stops a run with no new epoch for 15 minutes, then runs the frozen readout.
"""
import argparse, base64, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lcond_scale_cls import AREA, ROOT, TRAINER, ORDER, ARMS, STEPS, EPOCHS, need, read, enc, sha, dg, excl

NAMES = ('lcond_scale_cls.py', 'lcond_scale_run.py', 'lcond_scale_job.py', 'lcond_scale_score.py', 'approved_l1_score.py')
WMI = '452eef38a3e920de4e7ede39816f7cddad4a00a4d654c4cb3008c15769939eb8'
START = (b"$ErrorActionPreference='Stop'\r\n$root=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)\r\nSet-Location -LiteralPath $root\r\n"
         b"& (Join-Path $root 'envs\\py311\\python.exe') -I -B -X utf8 (Join-Path $PSScriptRoot 'lcond_scale_job.py') --worker\r\nexit $LASTEXITCODE\r\n")


def pack(dst):
    files = {n: (HERE/n).read_bytes() for n in NAMES}; files['protocol.md'] = (HERE.parents[1]/'docs/spec/labelled-source-scale.md').read_bytes()
    files['run_scale_classifier.ps1'] = START; files['bundle.json'] = enc({n: sha(b) for n, b in files.items()}); tag = 'solar-scale-cls-' + sha(files['bundle.json'])[:12]
    payload = {n: base64.b64encode(b).decode('ascii') for n, b in files.items()}
    installer = ("import base64,hashlib,json,sys\nfrom pathlib import Path\nD=Path(sys.executable).parents[2]/'code_releases'/TAG;B={k:base64.b64decode(v,validate=True) for k,v in PAYLOAD.items()};H=lambda b:hashlib.sha256(b).hexdigest();I=json.loads(B['bundle.json'])\n"
                 "if D.name!='solar-scale-cls-'+H(B['bundle.json'])[:12] or not all(H(B[k])==v for k,v in I.items()):raise ValueError('release digest mismatch')\n"
                 "if not D.exists():\n D.mkdir()\n for k,v in B.items():\n  with (D/k).open('xb') as f:f.write(v)\n"
                 "if set(B)!={p.name for p in D.iterdir()} or any((D/k).read_bytes()!=v for k,v in B.items()):raise ValueError('existing release differs')\nprint('staged',D.name)\n")
    with dst.open('x', encoding='utf-8') as f:
        f.write(installer.replace('TAG', repr(tag)).replace('PAYLOAD', repr(payload)))
    print(tag)


def bundle():
    p = HERE/'bundle.json'; b = read(p)
    need(HERE.name == 'solar-scale-cls-' + dg(p)[:12] and set(b) == set(NAMES) | {'protocol.md', 'run_scale_classifier.ps1'} and {x.name for x in HERE.iterdir() if x.name != '__pycache__'} == set(b) | {'bundle.json'}
         and all(dg(HERE/n) == h for n, h in b.items()), 'release differs')
    return dg(p)


def env():
    return os.environ | {'HF_HOME': str(ROOT/'cache/hf'), 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TORCH_HOME': str(ROOT/'cache/torch'),
                         'HF_HUB_DISABLE_TELEMETRY': '1', 'TEMP': str(ROOT/'cache/tmp'), 'TMP': str(ROOT/'cache/tmp'), 'PYTHONIOENCODING': 'utf-8'}


def state(status, **kw):
    p = AREA/('state_' + str(os.getpid()) + '.tmp'); p.write_bytes(enc({'status': status, 'updated': time.time(), **kw})); os.replace(p, AREA/'state.json')


def verify_run(arm, seed):
    d = AREA/f'{arm}_s{seed}'; o = read(d/'observed.json'); f = read(d/'first.json')
    need(o['verified'] and o['arm'] == arm and o['seed'] == seed and o['steps'] == STEPS and o['epochs'] == EPOCHS and o['batch'] == ARMS[arm][2]
         and o['loss_calls_half_hotspot'] == STEPS and o['init_equals_small_pool_trial'] and o['runner_sha'] == dg(HERE/'lcond_scale_run.py')
         and o['prepared_sha'] == dg(AREA/'prepared.json') and o['logits_sha'] == dg(d/'last_logits.npy') and o['weights_sha'] == dg(d/'last.pt')
         and f['head_change'] > 0 and f['init_sha'] == o['init_model'] and o['shared_max'] <= 512 * 2**20, 'run failed verification: ' + d.name)
    return o


def others_running():
    # Only trainer runs and other workers count; the launcher waits for the worker's first heartbeat and must not block it.
    q = ("@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -match 'lcond_scale_run\\.py|lcond_scale_job\\.py.*--worker' -and $_.ProcessId -ne %d }).Count" % os.getpid())
    return int(subprocess.check_output(['powershell', '-NoProfile', '-Command', q], text=True, timeout=30).strip())


def launch():
    h = bundle(); need((AREA/'prepared.json').is_file() and not (AREA/'state.json').exists() and dg(TRAINER/'wmi_start.ps1') == WMI, 'not prepared, already launched, or unverified launcher')
    need(others_running() == 0 and shutil.disk_usage(ROOT).free > 3 * 2**30, 'another trial process is running or disk too full')
    excl(AREA/'launch.json', {'release': h, 'prepared': dg(AREA/'prepared.json')}); state('launching')
    q = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(TRAINER/'wmi_start.ps1'), '-Script', str(HERE/'run_scale_classifier.ps1'), '-Log', str(AREA/'worker.log')],
                       capture_output=True, timeout=60)
    m = re.fullmatch(r'wmi create 0 pid ([1-9]\d*)', q.stdout.decode(errors='replace').strip())
    need(q.returncode == 0 and m is not None, 'WMI launch not confirmed; inspect before any relaunch')
    excl(AREA/'launched.json', {'pid': int(m.group(1))}); until = time.monotonic() + 180
    while time.monotonic() < until:
        s = read(AREA/'state.json')
        if s['status'] in ('training', 'trained', 'failed'):
            break
        time.sleep(3)
    print(json.dumps(read(AREA/'state.json')), flush=True)


def epochs_logged(log):
    if not log.exists():
        return 0
    found = re.findall(r'^\[ep (\d+)/%d\]' % EPOCHS, log.read_text(encoding='utf-8', errors='replace'), re.M)
    return int(found[-1]) if found else 0


def worker():
    child = None; arm = seed = None
    try:
        h = bundle(); need(read(AREA/'launch.json') == {'release': h, 'prepared': dg(AREA/'prepared.json')}, 'launch inputs changed')
        need(others_running() == 0, 'another trial process is running'); excl(AREA/f'worker_{os.getpid()}.json', {'pid': os.getpid(), 'release': h})
        receipts = {}
        for arm, seed in ORDER:
            d = AREA/f'{arm}_s{seed}'
            if d.exists():
                need((d/'observed.json').exists(), 'partial run present; inspect before rerun: ' + d.name)
                verify_run(arm, seed); receipts[d.name] = dg(d/'observed.json'); continue
            log = AREA/(d.name + '.log'); state('starting', arm=arm, seed=seed, finished=list(receipts)); t0 = time.monotonic(); last = t0; prior = -1
            with log.open('xb') as f:
                child = subprocess.Popen([sys.executable, '-I', '-B', '-X', 'utf8', str(HERE/'lcond_scale_run.py'), '--arm', arm, '--seed', str(seed)], env=env(), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
                while True:
                    try:
                        rc = child.wait(timeout=12); break
                    except subprocess.TimeoutExpired:
                        pass
                    if (d/'first.json').exists():
                        ep = epochs_logged(log)
                        if ep != prior:
                            prior = ep; last = time.monotonic()
                        need(time.monotonic() - last < 900, 'no new epoch for 15 minutes')
                        state('training', arm=arm, seed=seed, epochs_logged=ep, finished=list(receipts))
                    else:
                        need(time.monotonic() - t0 < 360, 'no verified first update within 6 minutes')
            child = None; need(rc == 0, f'trainer exit {rc} for {d.name}')
            verify_run(arm, seed); receipts[d.name] = dg(d/'observed.json')
        excl(AREA/'trained.json', {'receipts': receipts, 'prepared': dg(AREA/'prepared.json'), 'release': h}); state('scoring', finished=list(receipts))
        from lcond_scale_score import run as score
        score(); state('trained', finished=list(receipts), result_sha256=dg(AREA/'classification_result.json'))
    except BaseException as e:
        if child is not None and child.poll() is None:
            child.terminate(); child.wait(timeout=30)
        state('failed', arm=arm, seed=seed, error=type(e).__name__ + ': ' + str(e)); raise


def watch():
    s0 = read(AREA/'state.json'); key0 = (s0.get('arm'), s0.get('seed'))
    for i in range(6):
        s = read(AREA/'state.json'); key = (s.get('arm'), s.get('seed')); age = time.time() - s['updated']
        if s['status'] not in ('launching', 'starting', 'training', 'scoring') or age > 420:
            print(json.dumps({'event': 'terminal_or_stale', 'age_s': round(age), 'state': s}, ensure_ascii=False), flush=True); return
        if key != key0:
            print(json.dumps({'event': 'next_run', 'now': key, 'finished': len(s.get('finished', []))}), flush=True); key0 = key
        if i < 5:
            time.sleep(300)
    print(json.dumps({'event': 'watch_window_end', 'state': s}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); g = p.add_mutually_exclusive_group(required=True); g.add_argument('--pack', type=Path)
    for n in ('prepare', 'launch', 'worker', 'watch', 'status'):
        g.add_argument('--' + n, action='store_true')
    a = p.parse_args()
    if a.pack:
        pack(a.pack)
    elif a.prepare:
        bundle(); from lcond_scale_cls import prepare; prepare()
    elif a.status:
        print(json.dumps(read(AREA/'state.json'), ensure_ascii=False))
    else:
        {'launch': launch, 'worker': worker, 'watch': watch}[next(n for n in ('launch', 'worker', 'watch') if getattr(a, n))]()
