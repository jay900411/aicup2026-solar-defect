"""把要經 stdin 在 5090 執行的程式串成單一腳本：[選帶模組] ＋ [VLM_SCORES 一行] ＋ [JOB 一行] ＋ 驅動程式。
用法：
  python3 tools/make_stdin_bundle.py --driver tools/combo_band_driver.py --scores <vlm_ir_full_out.json> --out <bundle.py>
  python3 tools/make_stdin_bundle.py --driver tools/remote_monitor_job.py --no-module --job '{"log": "...", ...}' --out <bundle.py>
執行：ssh ... gpu5090 '<ROOT>\\envs\\py311\\python.exe -I -B -X utf8 -' < <bundle.py>"""
import argparse, ast, json, pathlib

REPO = pathlib.Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument('--driver', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--scores', help='VLM 全量判讀輸出（含 scores 欄位），會變成 VLM_SCORES')
ap.add_argument('--job', help='JSON 字串，會變成 JOB（給 remote_monitor_job.py）')
ap.add_argument('--no-module', action='store_true', help='不附加 src/spkit/ir_band_selection.py')
a = ap.parse_args()
parts = []
if not a.no_module:
    parts.append((REPO/'src/spkit/ir_band_selection.py').read_text(encoding='utf-8'))
parts.append('import json')
if a.scores:
    scores = json.loads(pathlib.Path(a.scores).read_text(encoding='utf-8'))['scores']
    parts.append('VLM_SCORES = json.loads(' + repr(json.dumps(scores)) + ')')
if a.job:
    parts.append('JOB = json.loads(' + repr(json.dumps(json.loads(a.job))) + ')')
parts.append((REPO/a.driver).read_text(encoding='utf-8'))
text = '\n\n'.join(parts) + '\n'
ast.parse(text)
pathlib.Path(a.out).write_text(text, encoding='utf-8')
print(json.dumps({'out': a.out, 'bytes': len(text.encode('utf-8')), 'with_scores': bool(a.scores), 'with_job': bool(a.job)}))
