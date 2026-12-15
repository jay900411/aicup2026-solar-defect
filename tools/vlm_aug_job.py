"""在獲准的 5090 工作區啟動一次：VLM 第二版（段 0 式偽彩色擴增）全量訓練＋判偽彩色影格 → 只新增組檔（底版 v49b）。
沿用灰階場測的共用卡保護與同期觀察。不登入、不上傳。
SP_ROOT 指向正式資料根目錄：python -I -B -u tools/vlm_aug_job.py --run --base <v49b的submission.json>
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gray_label_study as shared
import gray_vlm_field_job as J
import vlm_aug_fit_score as aug
sys.path.pop(0)
c = aug.c
RUN = 'aicup_solar_seg0aug_v1'
HOURS = 4
AFTER_HOURS = 16


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False); ap.add_argument('--base', type=Path, required=True)
    ap.add_argument('--run', action='store_true', required=True); ap.add_argument('--name', default=RUN)
    ap.add_argument('--arm', choices=('colour', 'gray', 'none', 'colourgan'), default='colour'); ap.add_argument('--synth', default=''); ap.add_argument('--refined', default='')
    ap.add_argument('--after', default='', help='先等這個完成標記檔出現（相對 SP_ROOT；只看存在），再開始計時與排隊；等超過 AFTER_HOURS 就寫 DONE exit=1')
    a = ap.parse_args()
    c.need(os.name == 'nt' and os.environ.get('SP_ROOT'), '需在正式 Windows GPU 工作區設定 SP_ROOT')
    root = Path(os.environ['SP_ROOT']).resolve(); base = a.base.resolve(strict=True); aug.color.baseline(root, base); name = a.name
    out = c.local(root, aug.OUTROOT+'/'+name); job = c.local(root, 'runs/research_20261203/vlm_seg0aug_jobs/'+name)
    c.need(not out.exists() and not job.exists() and not c.run_path(root, name).exists(), '輸出位置已存在，不覆寫或補跑'); J.NAME = name
    if a.synth: c.need((c.local(root, a.synth)/'DONE').is_file(), 'synthetic set incomplete')
    py = [sys.executable, '-I', '-B', '-u', '-X', 'utf8', str(HERE/'vlm_aug_fit_score.py')]
    extra = ['--arm', a.arm] + (['--synth', a.synth] if a.synth else []) + (['--refined', a.refined] if a.refined else [])
    stages = {s: py+[s, '--run', name, '--base', str(base)] + extra for s in ('run', 'build')}
    env = os.environ | {'SP_ROOT': str(root), 'TEMP': str(root/'cache/tmp'), 'TMP': str(root/'cache/tmp'), 'HF_HUB_OFFLINE': '1',
                        'TRANSFORMERS_OFFLINE': '1', 'PYTHONUTF8': '1', 'HF_HUB_DISABLE_TELEMETRY': '1'}
    job.mkdir(parents=True)
    if a.after:  # 用前一個工作的完成標記串接，不靠輪詢顯存（兩個大工作同時看到空卡會一起開跑）
        wait_end = time.monotonic() + AFTER_HOURS*3600; marker = c.local(root, a.after)
        print('[waiting for]', a.after, time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
        while not marker.is_file():
            if time.monotonic() > wait_end:
                with (job/'DONE').open('x', encoding='ascii') as f: f.write('DONE exit=1 stage=wait-after\n')
                raise SystemExit('predecessor never finished')
            time.sleep(60)
        print('[after]', marker.read_text(encoding='ascii', errors='replace').strip(), time.strftime('%H:%M:%S'), flush=True)
    end = time.monotonic()+HOURS*3600; obs = J.Observer(root); stage = 'run'; terminal = 'DONE exit=1 stage=preflight'
    try:
        for stage, cmd in stages.items():
            print('[stage]', stage, time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
            if stage == 'run': obs.begin()
            print('[room]', J.wait_for_room(root, J.START if stage == 'run' else J.BUILD, end), flush=True)
            with (job/(stage+'.log')).open('xb') as log:
                p = subprocess.Popen(cmd, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                print('[worker]', stage, 'pid', p.pid, flush=True)
                J.guard(p, root, lambda: shared.gpu()[0], end-time.monotonic())
        rec = json.loads((out/'delivery_add_only/delivery.json').read_bytes())
        c.need(rec['submission_sha256'] == c.file_sha(out/'delivery_add_only/submission.json') and rec['base_sha256'] == aug.color.BASE, 'unverified delivery')
        terminal = 'DONE exit=0 stage=full'; print('[verified candidate]', json.dumps({k: rec[k] for k in ('added', 'colour_boxes', 'submission_sha256')}), flush=True)
    finally:
        if terminal != 'DONE exit=0 stage=full': terminal = 'DONE exit=1 stage='+stage
        obs.close(terminal)
        with (job/'DONE').open('x', encoding='ascii') as f: f.write(terminal+'\n')
        print('[observation]', obs.error or 'ok', 'counter_errors', obs.counter_errors, flush=True)


if __name__ == '__main__': main()
