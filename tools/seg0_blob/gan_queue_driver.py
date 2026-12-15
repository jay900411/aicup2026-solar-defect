# 在 5090 執行（WMI 背景工作）：對抗式精修的工作佇列（12/01）。
#   等第一階段 g1 完成，再依「當下可用顯存」逐一開工作，最多同時 3 組，照順序：
#   第二階段 c1／c2／c3（gan_refine_cond.py --init g1，分類別精修優先），再補第一階段 g2／g3／g4（gan_refine_2f.py）。
#   開一組前：nvidia-smi 的可用顯存 ≥ 該組估計＋2 GB（估計：第二階段 12、g2／g3 11、g4 19 GB；g1 實測 10.6、g4 實測 17.4～18.3）；
#   開完等 180 秒讓顯存穩定才看下一組。排在前面的放不下時，後面的也先不開（照優先順序）。
#   g4 舊的半成品（沒有 DONE）先改名 g4_stopped_partial 保留，新的 g4 從頭跑。
#   每組輸出 gan2f/<名稱>.stdout.log；佇列紀錄 gan2f/queue.log；全部完成寫 gan2f/DONE_QUEUE（各組結束碼）。
import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth' / 'gan2f'
LOG = open(A / 'queue.log', 'a', encoding='utf-8')


def log(*s):
    print(time.strftime('%H:%M:%S'), *s, file=LOG, flush=True)


def g(name, ngf, nb, ln, ll, est):
    return (name, ['gan_refine_2f.py', '--cfg', name, '--ngf', str(ngf), '--nb', str(nb), '--lam-nce', str(ln), '--lam-low', str(ll), '--iters', '30000'],
            est, A / name)


def c(name, ln, est=12, extra=()):
    return ('cond_' + name, ['gan_refine_cond.py', '--cfg', name, '--init', 'g1', '--lam-nce', str(ln), '--iters', '15000', *extra], est, A / ('cond_' + name))


# 12/01 11:37 加 c6／c7：熱點、正常各一個產生器（--two-g；--cond 被 InstanceNorm 抵銷、無效）。
ALL = {j[0]: j for j in [c('c1', 1.0), c('c2', 0.5), c('c3', 0.25), c('c6', 1.0, 12, ('--two-g',)), c('c7', 0.5, 12, ('--two-g',)),
                         g('g2', 64, 9, 1.0, 0.0, 11), g('g3', 64, 9, 2.0, 20.0, 11), g('g4', 96, 12, 1.0, 5.0, 19)]}
# 12/01 07:27 加：可指定順序與佇列名（python gan_queue_driver.py g3,g4,g2 queue2）。重排時只放還沒開始的組；
#   輸出資料夾已存在（正在跑或已完成）的一律跳過，免得對同一個資料夾再開一份。
ORDER = sys.argv[1].split(',') if len(sys.argv) > 1 else ['cond_c1', 'cond_c2', 'cond_c3', 'g2', 'g3', 'g4']
JOBS = [ALL[n] for n in ORDER]
if len(sys.argv) > 2:
    LOG.close(); LOG = open(A / (sys.argv[2] + '.log'), 'a', encoding='utf-8')


def free_gb():
    r = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True)
    u, t = [float(x) for x in r.stdout.strip().splitlines()[0].split(',')[:2]]
    return (t - u) / 1024


log('queue start; waiting for g1/DONE')
while not (A / 'g1' / 'DONE').exists():
    time.sleep(60)
log('g1 done')
if (A / 'g4').exists() and not (A / 'g4' / 'DONE').exists():
    dst = A / 'g4_stopped_partial'
    if not dst.exists():
        (A / 'g4').rename(dst); log('renamed partial g4 ->', dst.name)
running, pending, rc = [], list(JOBS), {}
while pending or running:
    for item in running[:]:
        name, p, lf = item
        if p.poll() is not None:
            rc[name] = p.returncode; lf.close(); running.remove(item); log('finished', name, 'rc', p.returncode)
    if pending and len(running) < 3:
        name, args, est, out = pending[0]
        if (out / 'DONE').exists() or (len(sys.argv) > 1 and out.exists()):
            pending.pop(0); log('skip (already done or started elsewhere)', name)
            continue
        fg = free_gb()
        if fg >= est + 2:
            pending.pop(0)
            lf = open(A / (name + '.stdout.log'), 'w', encoding='utf-8')
            p = subprocess.Popen([sys.executable, '-B', '-X', 'utf8', str(REL / args[0])] + args[1:], stdout=lf, stderr=subprocess.STDOUT)
            running.append((name, p, lf)); log('started', name, 'pid', p.pid, 'free_gb', round(fg, 1))
            time.sleep(180)
            continue
    time.sleep(60)
(A / 'DONE_QUEUE').write_text(json.dumps(rc), encoding='utf-8')
log('all done', json.dumps(rc))
