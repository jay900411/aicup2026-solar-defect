# 本機（12/01）：第二階段三組的評估改到訓練結束後另外跑（小批次），並產生在 5090 上執行的看守程式。
# 緣起：gan_refine_cond.py 訓練完會在同一個程序裡評估，精修用每批 512 張、DINOv2 每批 256 張；c1 09:13 訓練結束後的評估
#   佔到 12.9 GB 專用＋12.9 GB 系統記憶體，拖慢另外兩組。c1 的權重已存，評估程序已停（09:33 查到後核對 PID 停掉）。
# 產出：
#   gan_cond_eval_<cfg>.py：由 gan_refine_cond.py 原始碼改出的「只評估」版——不訓練、直接載入 cond_<cfg>/G_ema.pt，
#     精修與 DINOv2 都改每批 64 張；其餘評估（每類 KID、轉移檢驗、抄襲檢查、樣本）逐字相同，寫 metrics.json、samples.npz、DONE。
#   gan_cond_posthoc_remote.py（經 stdin 送到 5090，用 WMI 派生 gan_cond_posthoc_driver.py）：
#     每 15 秒看 c2、c3 的 train.log；出現 "train done" 且 G_ema.pt 在 → 核對該 PID 的指令列含 "--cfg c2 "／"--cfg c3 " 才停掉它
#     （停的是它自己在程序內開始的大批次評估；權重已存）。評估一次只跑一組，依序 c1→c2→c3；全部完成後重開佇列 g3→g4→g2（queue3）。
#     紀錄 gan2f/posthoc.log；完成寫 gan2f/DONE_POSTHOC。
import base64
import os
import pathlib

W = pathlib.Path(__file__).resolve().parents[2]
J = pathlib.Path(os.environ['AICUP_WORK']) / 'v20' / 'hn_r1'
src = (W / 'tools/seg0_blob/gan_refine_cond.py').read_text(encoding='utf-8')
LAM = {'c1': '1.0', 'c2': '0.5', 'c3': '0.25'}


def make_eval(cfg):
    s = src
    reps = [
        ('a = ap.parse_args()', f"a = ap.parse_args(['--cfg', '{cfg}', '--init', 'g1', '--lam-nce', '{LAM[cfg]}', '--iters', '15000'])"),
        ('def refine(Gm, u8, bsz=512):', 'def refine(Gm, u8, bsz=64):'),
        ('        for i in range(0, len(u8), 256):\n            t = u8[i:i + 256]', '        for i in range(0, len(u8), 64):\n            t = u8[i:i + 64]'),
    ]
    for old, new in reps:
        assert s.count(old) == 1, old
        s = s.replace(old, new)
    i0 = s.index('iters = a.smoke if a.smoke else a.iters; bs = a.bs')
    i1 = s.index("log('train done', round(time.time() - t0, 1), 's')")
    i1 = s.index('\n', i1) + 1
    s = s[:i0] + ("G_ema.load_state_dict(torch.load(OUT / 'G_ema.pt', map_location=dev)); G_ema.eval()\n"
                  "log('posthoc eval start（程序內的大批次評估擠爆顯存、已停；這裡用每批 64 張重跑同一套評估）')\n") + s[i1:]
    assert 'optG.step()' not in s[i0:i0 + 400]
    return s


files = {f'gan_cond_eval_{c}.py': make_eval(c).encode('utf-8') for c in ('c1', 'c2', 'c3')}
driver = r'''# 5090（WMI）：第二階段的小批次評估看守程式。見 tools/seg0_blob/gan_cond_posthoc.py 檔頭。
import json, pathlib, subprocess, sys, time
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / 'gan2f'
LOG = open(A / 'posthoc.log', 'a', encoding='utf-8')
PIDS = {'c2': 3188, 'c3': 29972}


def log(*s):
    print(time.strftime('%H:%M:%S'), *s, file=LOG, flush=True)


def ps(q):
    return subprocess.run(['powershell', '-NoProfile', '-Command', q], capture_output=True, text=True).stdout.strip()


def cmdline(pid):
    return ps(f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine")


ready = ['c1']; done_eval = set(); running = None; handled = set()
log('posthoc start; c1 ready; watching c2/c3 for train done')
while len(done_eval) < 3:
    for cfg, pid in PIDS.items():
        if cfg in handled:
            continue
        d = A / f'cond_{cfg}'
        if (d / 'DONE').exists():
            handled.add(cfg); done_eval.add(cfg); log(cfg, 'already DONE in-process'); continue
        t = (d / 'train.log').read_text(encoding='utf-8', errors='replace') if (d / 'train.log').exists() else ''
        cl = cmdline(pid)
        alive = bool(cl)
        if 'train done' in t and (d / 'G_ema.pt').exists():
            if alive and f'--cfg {cfg} ' in cl and 'gan_refine_cond.py' in cl:
                ps(f'Stop-Process -Id {pid} -Force -ErrorAction SilentlyContinue'); log('stopped in-process eval', cfg, pid)
            elif alive:
                log('pid', pid, 'cmdline does not match, not stopping:', cl[-80:]); handled.add(cfg); continue
            handled.add(cfg); ready.append(cfg)
        elif not alive:
            log(cfg, 'process gone without train done'); handled.add(cfg); done_eval.add(cfg)
    if running is not None and running[1].poll() is not None:
        log('eval finished', running[0], 'rc', running[1].returncode); done_eval.add(running[0]); running[2].close(); running = None
    if running is None and ready:
        cfg = ready.pop(0)
        if (A / f'cond_{cfg}' / 'DONE').exists():
            done_eval.add(cfg); log(cfg, 'DONE exists, skip eval')
        else:
            lf = open(A / f'cond_{cfg}.posthoc.log', 'w', encoding='utf-8')
            running = (cfg, subprocess.Popen([sys.executable, '-B', '-X', 'utf8', str(REL / f'gan_cond_eval_{cfg}.py')], stdout=lf, stderr=subprocess.STDOUT), lf)
            log('eval started', cfg, 'pid', running[1].pid)
    time.sleep(15)
q = subprocess.Popen([sys.executable, '-B', '-X', 'utf8', str(REL / 'gan_queue_driver.py'), 'g3,g4,g2', 'queue3'],
                     creationflags=getattr(subprocess, 'DETACHED_PROCESS', 0) | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0))
log('queue3 started pid', q.pid)
(A / 'DONE_POSTHOC').write_text(json.dumps(sorted(done_eval)), encoding='utf-8')
log('all done')
'''
files['gan_cond_posthoc_driver.py'] = driver.encode('utf-8')
remote = r'''# 經 stdin 送到 5090：寫入「只評估」程式與看守程式，用 WMI 派生看守程式。
import base64, json, pathlib, subprocess, sys
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / 'gan2f'
if (A / 'posthoc.log').exists():
    raise SystemExit('posthoc already started')
FILES = json.loads(r"""__FILES__""")
for n, b in FILES.items():
    (REL / n).write_bytes(base64.b64decode(b)); print('wrote', n)
ps1 = REL / 'job_gan_posthoc.ps1'
ps1.write_text("$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\\py311\\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }\r\n"
               "$env:PYTHONIOENCODING = 'utf-8'\r\n$env:HF_HOME = Join-Path $Root 'cache\\hf'\r\n"
               '& "$Root\\envs\\py311\\python.exe" -B -X utf8 "$Root\\code_releases\\hardneg-fb291de\\gan_cond_posthoc_driver.py"\r\n', encoding='ascii')
r = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(REL / 'wmi_start.ps1'), '-Script', str(ps1), '-Log', str(A / 'posthoc_job.log')], capture_output=True)
print('start rc', r.returncode, r.stdout.decode('utf-8', 'replace').strip()[-120:])
'''
remote = remote.replace('__FILES__', __import__('json').dumps({k: base64.b64encode(v).decode() for k, v in files.items()}))
(J / 'gan_cond_posthoc_remote.py').write_text(remote, encoding='utf-8')
for k, v in files.items():
    (J / k).write_bytes(v)
print('ok', {k: len(v) for k, v in files.items()})
