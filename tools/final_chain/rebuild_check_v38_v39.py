# 本機：逐位元重建檢查（任務 #64）——用 repo 裡的 build_v38_boxes.py、build_v38c_boxes.py、build_v39.py，把輸出導到暫存資料夾重跑，
# 比對 MD5 是否和已上傳的檔案相同。輸入照原樣讀上傳資料夾（每一步只驗「給定輸入，這一步是否可重現」），不覆寫任何已上傳檔案。
import hashlib, os, pathlib, re, subprocess, sys
W = pathlib.Path(__file__).resolve().parents[2]
TMP = pathlib.Path(os.environ['AICUP_WORK']) / 'rebuild_check'; TMP.mkdir(exist_ok=True)
up = pathlib.Path(__import__('os').environ.get('AICUP_UPLOAD') or pathlib.Path.home() / 'Downloads/aicup_upload')
STEPS = [('build_v38_boxes.py', 'v38_v35c_irens_biascorr', 'd = up / name; d.mkdir(exist_ok=True)', "d = pathlib.Path(r'{T}') / name; d.mkdir(exist_ok=True)"),
         ('build_v38c_boxes.py', 'v38c_v35c_irens_seg0only', "d = up / 'v38c_v35c_irens_seg0only'; d.mkdir(exist_ok=True)", "d = pathlib.Path(r'{T}') / 'v38c_v35c_irens_seg0only'; d.mkdir(exist_ok=True)"),
         ('build_v39.py', 'v39a_v35d_plus_v38c_seg0boxes', "dd = up / 'v39a_v35d_plus_v38c_seg0boxes'; dd.mkdir(exist_ok=True)", "dd = pathlib.Path(r'{T}') / 'v39a_v35d_plus_v38c_seg0boxes'; dd.mkdir(exist_ok=True)")]
env = dict(os.environ)
for script, name, old, new in STEPS:
    s = (W / 'tools/seg0_blob' / script).read_text(encoding='utf-8')
    n = s.count(old)
    assert n == 1, (script, n)
    s = s.replace(old, new.replace('{T}', str(TMP)))
    s = s.replace('W = pathlib.Path(__file__).resolve().parents[2]', f"W = pathlib.Path(r'{W}')")  # 副本放在暫存資料夾，repo 位置要寫死
    p = TMP / ('_' + script); p.write_text(s, encoding='utf-8')
    r = subprocess.run([sys.executable, '-I', str(p)], capture_output=True, text=True, env=env, cwd=str(TMP))
    if r.returncode != 0:
        print(script, 'FAILED', r.stderr[-400:]); continue
    a = hashlib.md5((up / name / 'submission.json').read_bytes()).hexdigest()
    b = hashlib.md5((TMP / name / 'submission.json').read_bytes()).hexdigest()
    print('%-22s 原檔 %s  重建 %s  %s' % (script, a, b, '相同' if a == b else '不同'))
