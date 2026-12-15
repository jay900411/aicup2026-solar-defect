"""5090 背景工作：等前一個工作的完成標記（--after）出現、顯卡空出來，再跑可見光裂縫精修器 crack_gan_eo.py。不登入、不上傳。
- 排隊：先等 --after 檔存在（只看檔案存在，內容照抄進紀錄；前一個失敗也接著跑，兩者互不相依），再等整卡剩餘 ≥ NEED、使用率 ≤ 20、
  沒有本專案的訓練程序（vlm_aug_study.TRAINERS），且 3 秒後重看一次仍成立。
- 資料碟剩餘須 > 1.3 GiB（精修器約寫 0.2 GB；其他工作的保護線是 1 GiB，不擠到它們）。
- 跑的期間整卡剩餘跌破 vlm_aug_study.FLOOR 就只停自己的子程序。
- 完成標記寫在 runs/synth_keep/aicup_synth/crack_gan_jobs/<name>/DONE（行首 'DONE exit=0|1'）。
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
NEED, WAIT_HOURS = 16000, 10


def need(ok, msg):
    if not ok: raise SystemExit(msg)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--name', required=True); ap.add_argument('--after', required=True)
    ap.add_argument('--boxes', required=True); ap.add_argument('--boxes-sha256', required=True)
    ap.add_argument('--cfg', default='e1'); ap.add_argument('--iters', type=int, default=10000); a = ap.parse_args()
    job = ROOT/'runs/synth_keep/aicup_synth/crack_gan_jobs'/a.name; need(not job.exists(), 'job folder exists; never overwrite')
    need(not (ROOT/'runs/synth_keep/aicup_synth/crack_gan'/a.cfg).exists(), 'refiner output exists')
    job.mkdir(parents=True); stage = 'wait-after'; end = time.monotonic() + WAIT_HOURS*3600
    try:
        print('[waiting for]', a.after, time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
        while not (ROOT/a.after).is_file():
            need(time.monotonic() < end, 'predecessor never finished'); time.sleep(60)
        print('[after]', (ROOT/a.after).read_text(encoding='ascii', errors='replace').strip(), time.strftime('%H:%M:%S'), flush=True)
        stage = 'wait-gpu'
        while True:
            need(S.shutil_free(ROOT) > 1.3*2**30, 'data disk below 1.3 GiB')
            free, util = S.gpu(); busy = S.trainers()
            if busy == 0 and free >= NEED and util <= 20:
                time.sleep(3); free, util = S.gpu()
                if free >= NEED and util <= 20 and S.trainers() == 0: break
            need(time.monotonic() < end, f'GPU never freed (free={free} util={util} trainers={busy})'); time.sleep(60)
        stage = 'refiner'
        cmd = [sys.executable, '-I', '-B', '-u', '-X', 'utf8', str(HERE/'crack_gan_eo.py'), '--cfg', a.cfg, '--boxes', a.boxes,
               '--boxes-sha256', a.boxes_sha256, '--iters', str(a.iters)]
        env = {**os.environ, 'SP_ROOT': str(ROOT), 'TEMP': str(ROOT/'cache/tmp'), 'TMP': str(ROOT/'cache/tmp'), 'HF_HOME': str(ROOT/'cache/hf'),
               'TORCH_HOME': str(ROOT/'cache/torch'), 'HF_HUB_OFFLINE': '1', 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8'}
        print('[run]', ' '.join(cmd[6:]), time.strftime('%H:%M:%S'), f'free_mib={free}', flush=True)
        child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                try: child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    cur, _ = S.gpu(); need(cur >= S.FLOOR, f'whole-card free fell to {cur} MiB; stopping own child')
        finally:
            if child.poll() is None: child.terminate(); child.wait(timeout=25)
        need(child.returncode == 0, f'refiner exit {child.returncode}')
        (job/'DONE').write_text('DONE exit=0 stage=full\n', encoding='ascii'); print('[exit] DONE exit=0 stage=full', time.strftime('%H:%M:%S'), flush=True)
    except BaseException:
        if not (job/'DONE').exists(): (job/'DONE').write_text(f'DONE exit=1 stage={stage}\n', encoding='ascii')
        raise


if __name__ == '__main__': main()
