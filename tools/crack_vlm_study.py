"""5090 背景工作：裂縫 VLM 留出比較（第 3 折＝G01、G07、G10、G12 留出），排在可見光裂縫精修器之後。不讀中途成績、不上傳。
各臂依序：z0（零樣本、不訓練；另判 v49b 全部可見光框＝可部署的零樣本候選）→ real（只用真資料訓練）→ synref（＋精修合成）→ synraw（＋未精修合成）。
- 排隊：先等 --after 檔存在（內容照抄進紀錄），每臂開跑前等整卡剩餘 ≥ START、使用率 ≤ 20、沒有本專案訓練程序（3 秒後重看仍成立）。
- 前置檔案不齊的臂（例如精修失敗、沒有 refined/）記為 skipped，接著跑下一臂；有臂失敗時照樣跑完其餘臂，最後 DONE 寫 exit=1。
- 跑的期間整卡剩餘跌破 FLOOR 就只停自己的子程序。
結果：runs/research_20261203/crack_vlm_folds/<臂>_f3_s0/result.json；完成標記 runs/research_20261203/crack_vlm_folds/DONE（行首 'DONE exit=0|1'）。
"""
import argparse
import json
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
OUT = 'runs/research_20261203/crack_vlm_folds'
SYN = 'runs/synth_keep/aicup_synth/crack_eo_v4'
REF = 'runs/synth_keep/aicup_synth/crack_gan/e1/refined'
BOXES = 'code_releases/aicup_solar_seg0aug_087f44f/inputs/v49b.json'
ARMS = (('z0', ['--zero-shot', '--test-eo']), ('real', []), ('synref', ['--synth', SYN, '--refined', REF]), ('synraw', ['--synth', SYN]))
TRAINERS = (*S.TRAINERS, 'crack_vlm_fold.py', 'crack_gan_eo.py')
START, FLOOR, WAIT_HOURS = 24427, 2048, 12


def need(ok, msg):
    if not ok: raise SystemExit(msg)


def trainers():
    import psutil
    me = psutil.Process(); excluded = {me.pid, *(p.pid for p in me.parents())}; n = 0
    for p in psutil.process_iter(['name']):
        if (p.info['name'] or '').lower() != 'python.exe' or p.pid in excluded: continue
        try:
            if any(pathlib.Path(s).name in TRAINERS for s in p.cmdline()): n += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied): continue
    return n


def wait_start(end):
    while True:
        need(S.shutil_free(ROOT) > 2**30, 'data disk below 1 GiB')
        free, util = S.gpu(); busy = trainers()
        if busy == 0 and free >= START and util <= 20:
            time.sleep(3); free, util = S.gpu()
            if free >= START and util <= 20 and trainers() == 0: return free
        need(time.monotonic() < end, f'GPU never freed (free={free} util={util} trainers={busy})'); time.sleep(60)


def ready(extra):
    if '--refined' in extra:
        ref = ROOT/extra[extra.index('--refined') + 1]
        if not ref.is_dir() or not any(ref.glob('*.png')): return False
    if '--synth' in extra:
        sd = ROOT/extra[extra.index('--synth') + 1]
        if not (sd/'DONE').is_file(): return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--after', required=True); a = ap.parse_args()
    dest = ROOT/OUT; need(not dest.exists(), 'study directory exists; never overwrite or resume')
    end = time.monotonic() + WAIT_HOURS*3600
    print('[waiting for]', a.after, time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
    while not (ROOT/a.after).is_file():
        need(time.monotonic() < end, 'predecessor never finished'); time.sleep(60)
    print('[after]', (ROOT/a.after).read_text(encoding='ascii', errors='replace').strip(), time.strftime('%H:%M:%S'), flush=True)
    dest.mkdir(parents=True); status = {}
    env = {**os.environ, 'SP_ROOT': str(ROOT), 'TEMP': str(ROOT/'cache/tmp'), 'TMP': str(ROOT/'cache/tmp'), 'HF_HOME': str(ROOT/'cache/hf'),
           'TORCH_HOME': str(ROOT/'cache/torch'), 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8'}
    try:
        for arm, extra in ARMS:
            if not ready(extra):
                status[arm] = 'skipped: prerequisite missing'; print('[skip]', arm, status[arm], flush=True); continue
            free = wait_start(end)
            cmd = [sys.executable, '-I', '-B', '-u', '-X', 'utf8', str(HERE/'crack_vlm_fold.py'), '--code', str(ROOT/S.CODE),
                   '--split-json', str(ROOT/'data/derived/split_gray4.json'), '--fold', '3', '--boxes', str(ROOT/BOXES),
                   '--out', f'{OUT}/{arm}_f3_s0', *[str(ROOT/x) if x.startswith('runs/') else x for x in extra]]
            print(f'[run] {arm} {time.strftime("%H:%M:%S")} free_mib={free}', flush=True)
            child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            try:
                while child.poll() is None:
                    try: child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        cur, _ = S.gpu()
                        if cur < FLOOR: child.terminate(); child.wait(timeout=25); raise RuntimeError(f'whole-card free fell to {cur} MiB; stopped own child')
            except RuntimeError as e:
                status[arm] = f'stopped: {e}'; print('[stopped]', arm, e, flush=True); continue
            finally:
                if child.poll() is None: child.terminate(); child.wait(timeout=25)
            res = dest/f'{arm}_f3_s0'/'result.json'
            status[arm] = 'ok' if child.returncode == 0 and res.is_file() else f'exit {child.returncode}'
            print('[arm]', arm, status[arm], time.strftime('%H:%M:%S'), flush=True)
    finally:
        (dest/'status.json').write_text(json.dumps(status, sort_keys=True), encoding='utf-8')
        ok = bool(status) and all(v == 'ok' or v.startswith('skipped') for v in status.values()) and any(v == 'ok' for v in status.values())
        (dest/'DONE').write_text(f'DONE exit={0 if ok else 1} stage=full\n', encoding='ascii'); print('[exit]', status, flush=True)


if __name__ == '__main__': main()
