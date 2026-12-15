# 本機：今天第二格的最終檔候選，兩種都先組好（依第一格 v38c 的結果二選一）：
#   v39a＝v35d 的標籤（v35c＋還原灰階 58）＋v38c 的段 0 IR 框；v35d 原檔＝v35d 的標籤＋現行框。
# 核對：v35d 與 v35c 的物件逐一對應、只差標籤／成因；v38c 與 v35c 只差段 0 IR 的座標。
import json, os, pathlib, subprocess, sys
up = pathlib.Path(__import__('os').environ.get('AICUP_UPLOAD') or pathlib.Path.home() / 'Downloads/aicup_upload')
W = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(W / 'tools/final_chain'))
from chain_guard import load, save  # noqa: E402  （12/01 加：輸入核 MD5、輸出不覆寫不同內容）
c = load(up / 'v35c_v34k_plus_rest103/submission.json', '4008aa2c306fcfdff4864c75b313e7c1')
d = load(up / 'v35d_v35c_restore_gray58/submission.json', 'aa3d16c3ff6ace06ec4c504fe3bd1cb4')
b = load(up / 'v38c_v35c_irens_seg0only/submission.json', 'e1984887c30a6460353c9a98767a356f')
assert set(c) == set(d) == set(b)
nlab = nbox = 0; out = {}
for k in c:
    assert len(c[k]) == len(d[k]) == len(b[k]), k
    new = []
    for oc, od, ob in zip(c[k], d[k], b[k]):
        assert oc['points'] == od['points'], k          # v35d 只改標籤
        assert {x: y for x, y in oc.items() if x != 'points'} == {x: y for x, y in ob.items() if x != 'points'}, k  # v38c 只改座標
        nlab += int(oc.get('label') != od.get('label')); nbox += int(oc['points'] != ob['points'])
        oo = dict(od); oo['points'] = ob['points']; new.append(oo)
    out[k] = new
print('v35d 改標籤', nlab, '｜v38c 改框', nbox)
dd = up / 'v39a_v35d_plus_v38c_seg0boxes'; dd.mkdir(exist_ok=True)
bts = json.dumps(out, ensure_ascii=False, separators=(',', ':')).encode('utf-8'); h = save(dd / 'submission.json', bts, '175588b7494a20e66cf10364f2b77a5b')
print('v39a MD5', h)
kit = pathlib.Path(os.environ['AICUP_WORK']) / 'kit'
r = subprocess.run([sys.executable, '-I', str(kit / 'make_submission.py'), '--check', str(dd / 'submission.json'), '--test-images', str(kit / 'test_images.csv')], capture_output=True, text=True)
print(r.stdout.strip().splitlines()[0] if r.stdout.strip() else r.stderr[-300:])
