"""5090 背景工作：等前一個工作的完成標記出現 → CPU 預檢（同一組參數加 --check-batch）→ 等顯卡空出來 → 跑同包 tools/ 裡的一支程式 → 寫自己的完成標記。
不登入、不上傳。用完成標記串接，不靠輪詢顯存（兩個大工作同時看到空卡會一起開跑）。
  python gpu_chain_job.py --name N --after <標記檔> --tool crack_vlm_fold.py [--precheck] -- <程式參數...>
- --after：只看檔案存在（內容照抄進紀錄）；前一個失敗也接著跑。等超過 WAIT_HOURS 就寫 DONE exit=1。
- --precheck：把參數裡的「--out X」拿掉、加 --check-batch，在 CPU（CUDA 隱藏）先跑一次；失敗就不開 GPU，寫 DONE exit=1。
- 開跑條件：資料碟 > 1 GiB、整卡剩餘 ≥ --need-mib、使用率 ≤ 20、沒有本專案訓練程序，3 秒後重看仍成立。跑的期間整卡剩餘跌破 FLOOR 只停自己的子程序。
完成標記：runs/research_20261203/chain_jobs/<name>/DONE（行首 'DONE exit=0|1'）。
"""
import argparse
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vlm_aug_study as S
sys.path.pop(0)
ROOT = pathlib.Path(sys.executable).resolve().parents[2]
TRAINERS = (*S.TRAINERS, 'crack_vlm_fold.py', 'crack_gan_eo.py', 'crack_gan_eo_v2.py', 'hot_gan_colour.py', 'hot_gan_colour_v2.py')
FLOOR, WAIT_HOURS = 2048, 16


def need(ok, msg):
    if not ok: raise SystemExit(msg)


def trainers():
    import psutil
    me = psutil.Process(); excluded = {me.pid, *(p.pid for p in me.parents())}; n = 0
    for p in psutil.process_iter(['name']):
        if (p.info['name'] or '').lower() != 'python.exe' or p.pid in excluded: continue
        try:
            script = next((pathlib.Path(s).name for s in p.cmdline()[1:] if s.lower().endswith('.py')), None)   # 主程式＝第一個 .py；排隊外殼的 --tool 參數不算
            if script in TRAINERS: n += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied): continue
    return n


def main():
    argv = sys.argv[1:]; need('--' in argv, 'program arguments must follow --'); cut = argv.index('--')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--name', required=True); ap.add_argument('--after', default=''); ap.add_argument('--tool', required=True)
    ap.add_argument('--need-mib', type=int, default=24427); ap.add_argument('--precheck', action='store_true')
    a = ap.parse_args(argv[:cut]); rest = argv[cut + 1:]
    need((HERE/a.tool).is_file() and '/' not in a.tool and '\\' not in a.tool, 'tool must be a file in this package')
    job = ROOT/'runs/research_20261203/chain_jobs'/a.name; need(not job.exists(), 'job folder exists; never overwrite')
    job.mkdir(parents=True); stage = 'wait-after'; end = time.monotonic() + WAIT_HOURS*3600
    env = {**os.environ, 'SP_ROOT': str(ROOT), 'TEMP': str(ROOT/'cache/tmp'), 'TMP': str(ROOT/'cache/tmp'), 'HF_HOME': str(ROOT/'cache/hf'),
           'TORCH_HOME': str(ROOT/'cache/torch'), 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8'}
    py = [sys.executable, '-I', '-B', '-u', '-X', 'utf8', str(HERE/a.tool)]
    try:
        if a.after:
            print('[waiting for]', a.after, time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
            while not (ROOT/a.after).is_file():
                need(time.monotonic() < end, 'predecessor never finished'); time.sleep(60)
            print('[after]', (ROOT/a.after).read_text(encoding='ascii', errors='replace').strip(), time.strftime('%H:%M:%S'), flush=True)
        if a.precheck:
            stage = 'precheck'; pre = list(rest)
            if '--out' in pre: i = pre.index('--out'); del pre[i:i + 2]
            r = subprocess.run(py + pre + ['--check-batch'], cwd=ROOT, env={**env, 'CUDA_VISIBLE_DEVICES': ''}, capture_output=True, text=True,
                               encoding='utf-8', errors='replace', timeout=3600)
            for line in r.stdout.splitlines():
                if line.startswith(('[setup]', '[batch-check]', '[synth-check]', '[survival]')): print('[precheck]', line[:600], flush=True)
            need(r.returncode == 0, 'precheck failed: ' + (r.stderr or r.stdout)[-1500:])
        stage = 'wait-gpu'
        while True:
            need(S.shutil_free(ROOT) > 2**30, 'data disk below 1 GiB')
            free, util = S.gpu(); busy = trainers()
            if busy == 0 and free >= a.need_mib and util <= 20:
                time.sleep(3); free, util = S.gpu()
                if free >= a.need_mib and util <= 20 and trainers() == 0: break
            need(time.monotonic() < end, f'GPU never freed (free={free} util={util} trainers={busy})'); time.sleep(60)
        stage = 'run'; print('[run]', a.tool, ' '.join(rest)[:400], time.strftime('%H:%M:%S'), f'free_mib={free}', flush=True)
        child = subprocess.Popen(py + rest, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                try: child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    cur, _ = S.gpu(); need(cur >= FLOOR, f'whole-card free fell to {cur} MiB; stopping own child')
        finally:
            if child.poll() is None: child.terminate(); child.wait(timeout=25)
        need(child.returncode == 0, f'{a.tool} exit {child.returncode}')
        (job/'DONE').write_text('DONE exit=0 stage=full\n', encoding='ascii'); print('[exit] DONE exit=0 stage=full', time.strftime('%H:%M:%S'), flush=True)
    except BaseException:
        if not (job/'DONE').exists(): (job/'DONE').write_text(f'DONE exit=1 stage={stage}\n', encoding='ascii')
        raise


if __name__ == '__main__': main()
