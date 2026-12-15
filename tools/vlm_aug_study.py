"""擴增比較（12/03 晚）：第 1 折（留出 G04）依序跑三臂——對照（none）、測試 1（gray）、測試 2（colour）。
等前一個 GPU 工作結束才開始；共用卡保護同 gray_label_study（開跑需整卡剩 ≥24,427 MiB、使用率 ≤20%；執行中整卡剩 <2,048 MiB 就停自己的程序）。
不讀中途成績；只寫 runs/research_20261203/vlm_aug_folds/<臂>_f1_s0/result.json 與完成標記。
  python -I -B -u tools/vlm_aug_study.py --run
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
SETS = {'base': ('runs/research_20261203/vlm_aug_folds', (('ctrl', 'none'), ('gray', 'gray'), ('colour', 'colour')), []),
        'syn': ('runs/research_20261203/vlm_aug_folds_syn', (('graysyn', 'gray'), ('coloursyn', 'colour')),
                ['--synth', 'runs/synth_keep/aicup_synth/vlm2f_g1'])}
OUT, ARMS, EXTRA = SETS['base']
FOLD = 1
ARGS = dict(epochs=3, neg_per_pos=6, pos_balance='none', seed=0, micro=4, accum=4, batch_infer=4, lr=1e-4, r=16, max_steps=0, eval_limit=0)
INPUTS = {'data/derived/split_gray4.json': None, 'runs/research_20261125/hot_entities_gtidx.json': 'b8947348fc860b28ec6330754ffbf89da60442cf373370a24fd86afa9b180e80'}
CODE = 'code_releases/vlmhn-5bd76ec/src'
START, FLOOR, WAIT_HOURS = 24427, 2048, 3
TRAINERS = ('vlm_train_ir_gray.py', 'vlm_train_ir_aug.py', 'vlm_aug_fit_score.py', 'gray_vlm_fullfit.py', 'train_cls.py', 'vlm_train_ir_hardneg.py')


def need(ok, msg):
    if not ok: raise ValueError(msg)


def gpu():
    lines = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, check=True, timeout=15).stdout.strip().splitlines()
    need(len(lines) == 1, 'single measured GPU only'); idx, free, util = map(int, lines[0].split(',')); need(idx == 0, 'device'); return free, util


def trainers():
    import psutil
    me = psutil.Process(); excluded = {me.pid, *(p.pid for p in me.parents())}; n = 0
    for p in psutil.process_iter(['name']):
        if (p.info['name'] or '').lower() != 'python.exe' or p.pid in excluded: continue
        try:
            script = next((Path(s).name for s in p.cmdline()[1:] if s.lower().endswith('.py')), None)   # 主程式＝第一個 .py；排隊外殼的 --tool 參數不算
            if script in TRAINERS: n += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied): continue
    return n


def wait_start(root):
    end = time.monotonic() + WAIT_HOURS*3600
    while True:
        need(shutil_free(root) > 2**30, 'data disk below 1 GiB')
        free, util = gpu(); busy = trainers()
        if busy == 0 and free >= START and util <= 20:
            time.sleep(3); free, util = gpu()
            if free >= START and util <= 20 and trainers() == 0: return free
        need(time.monotonic() < end, f'GPU never freed (free={free} util={util} trainers={busy})')
        time.sleep(60)


def shutil_free(root):
    import shutil
    return shutil.disk_usage(root).free


def command(root, arm, aug):
    cmd = [sys.executable, '-I', '-B', '-u', '-X', 'utf8', str(HERE/'vlm_train_ir_aug.py'), '--code', str(root/CODE),
           '--split-json', str(root/'data/derived/split_gray4.json'), '--entity-json', str(root/'runs/research_20261125/hot_entities_gtidx.json'),
           '--fold', str(FOLD), '--question', 'examples', '--aug', aug, '--out', f'{OUT}/{arm}_f{FOLD}_s0']
    for k, v in ARGS.items(): cmd.extend(['--'+k.replace('_', '-'), str(v)])
    if EXTRA: cmd.extend([EXTRA[0], str(root/EXTRA[1])])
    return cmd


def main():
    global OUT, ARMS, EXTRA
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--run', action='store_true', required=True)
    ap.add_argument('--set', choices=tuple(SETS), default='base'); a = ap.parse_args(); OUT, ARMS, EXTRA = SETS[a.set]
    root = Path(os.environ.get('SP_ROOT') or Path(sys.executable).parents[2]).resolve(); dest = root/OUT
    if EXTRA: need((root/EXTRA[1]/'DONE').is_file() and (root/EXTRA[1]/'manifest.json').is_file(), 'synthetic set is not complete')
    if a.set != 'base':  # 排在第一組之後，避免兩組同時看到空卡而一起開跑
        end = time.monotonic() + 5*3600
        while not (root/SETS['base'][0]/'DONE').is_file():
            need(time.monotonic() < end, 'base study never finished'); time.sleep(60)
        print('[base study]', (root/SETS['base'][0]/'DONE').read_text(encoding='ascii').strip(), flush=True)
    need(not dest.exists(), 'study directory exists; never overwrite or resume')
    for rel, digest in INPUTS.items():
        if digest: need(hashlib.sha256((root/rel).read_bytes()).hexdigest() == digest, 'input changed: '+rel)
    for n in ('vlm_train_ir_aug.py', 'gray_label_packet.py', 'gray_label_refs.py'): need((HERE/n).is_file(), 'missing trainer member '+n)
    env = {**os.environ, 'SP_ROOT': str(root), 'TEMP': str(root/'cache/tmp'), 'TMP': str(root/'cache/tmp'), 'HF_HOME': str(root/'cache/hf'),
           'TORCH_HOME': str(root/'cache/torch'), 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8'}
    print('[waiting for GPU]', datetime.now().isoformat(timespec='seconds'), flush=True)
    dest.mkdir(parents=True); receipts = {}; stage = 'preflight'
    try:
        for arm, aug in ARMS:
            stage = arm; free = wait_start(root); cmd = command(root, arm, aug)
            print(f'[run] {arm} aug={aug} {datetime.now().isoformat(timespec="seconds")} free_mib={free}', flush=True)
            child = subprocess.Popen(cmd, cwd=root, env=env, stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            try:
                while child.poll() is None:
                    try: child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        cur, _ = gpu(); need(cur >= FLOOR, f'whole-card free fell to {cur} MiB; stopping own child')
            finally:
                if child.poll() is None: child.terminate(); child.wait(timeout=25)
            need(child.returncode == 0, f'{arm} exit {child.returncode}')
            res = dest/f'{arm}_f{FOLD}_s0'/'result.json'; need(res.is_file() and res.stat().st_size > 0, 'missing result')
            receipts[arm] = hashlib.sha256(res.read_bytes()).hexdigest(); print(f'[receipt] {arm} {receipts[arm][:16]}', flush=True)
        (dest/'outputs.sha256.json').write_text(json.dumps(receipts, sort_keys=True), encoding='utf-8')
        (dest/'DONE').write_text('DONE exit=0 stage=full\n', encoding='ascii'); print('[exit] DONE exit=0 stage=full', flush=True)
    except Exception:
        if not (dest/'DONE').exists(): (dest/'DONE').write_text(f'DONE exit=1 stage={stage}\n', encoding='ascii')
        raise


if __name__ == '__main__': main()
