"""在獲准的 5090 工作區啟動一次：偽彩色影格 VLM 盲判 → 只新增組檔（底版 v49b）。沿用灰階場測的共用卡保護與同期觀察。不登入、不上傳。

SP_ROOT 指向正式資料根目錄：python -I -B -u tools/gray_vlm_color_job.py --run --base <v49b的submission.json>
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
import gray_vlm_field_color as color
import gray_vlm_field_job as J
sys.path.pop(0)
c = color.c
TRAIN = 'aicup_solar_gray_examples_v1'
HOURS = 3


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False); ap.add_argument('--base', type=Path, required=True)
    ap.add_argument('--run', action='store_true', required=True); a = ap.parse_args()
    c.need(os.name == 'nt' and os.environ.get('SP_ROOT'), '需在正式 Windows GPU 工作區設定 SP_ROOT')
    root = Path(os.environ['SP_ROOT']).resolve(); base = a.base.resolve(strict=True); color.baseline(root, base)
    out = c.local(root, color.OUTROOT+'/'+TRAIN); job = c.local(root, 'runs/research_20261203/gray_vlm_color_jobs/'+TRAIN)
    c.need(not out.exists() and not job.exists(), '輸出位置已存在，不覆寫或補跑'); J.NAME = 'aicup_solar_gray_color_v1'
    py = [sys.executable, '-I', '-B', '-u', '-X', 'utf8', str(HERE/'gray_vlm_field_color.py')]
    stages = {s: py+[s, '--run', TRAIN, '--base', str(base)] for s in ('score', 'build')}
    env = os.environ | {'SP_ROOT': str(root), 'TEMP': str(root/'cache/tmp'), 'TMP': str(root/'cache/tmp'), 'HF_HUB_OFFLINE': '1',
                        'TRANSFORMERS_OFFLINE': '1', 'PYTHONUTF8': '1', 'HF_HUB_DISABLE_TELEMETRY': '1'}
    job.mkdir(parents=True); end = time.monotonic()+HOURS*3600; obs = J.Observer(root); stage = 'score'; terminal = 'DONE exit=1 stage=preflight'
    try:
        for stage, cmd in stages.items():
            print('[stage]', stage, time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
            if stage == 'score': obs.begin()
            print('[room]', J.wait_for_room(root, J.START if stage == 'score' else J.BUILD, end), flush=True)
            with (job/(stage+'.log')).open('xb') as log:
                p = subprocess.Popen(cmd, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                print('[worker]', stage, 'pid', p.pid, flush=True)
                J.guard(p, root, lambda: shared.gpu()[0], end-time.monotonic())
        rec = json.loads((out/'delivery_add_only/delivery.json').read_bytes())
        c.need(rec['submission_sha256'] == c.file_sha(out/'delivery_add_only/submission.json') and rec['base_sha256'] == color.BASE, 'unverified delivery')
        terminal = 'DONE exit=0 stage=full'; print('[verified colour candidate]', json.dumps({k: rec[k] for k in ('added', 'colour_boxes', 'submission_sha256')}), flush=True)
    finally:
        if terminal != 'DONE exit=0 stage=full': terminal = 'DONE exit=1 stage='+stage
        obs.close(terminal)
        with (job/'DONE').open('x', encoding='ascii') as f: f.write(terminal+'\n')
        print('[observation]', obs.error or 'ok', 'counter_errors', obs.counter_errors, flush=True)


if __name__ == '__main__': main()
