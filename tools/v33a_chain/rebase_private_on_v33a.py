# 本機（11/28，#169）：私有期三份檔改以 v33a 為底重組。v33a＝v25 把 70 個段 0 熱點旗標改正常（物件順序與座標同 v25）。
# 做法：對 v30a_restore_gray58、pw_A2_v25_noseg1crack14、pw_A3_v25_f2gray9 各自套上「v25→v33a 的 70 處改動」。
# 檢查：v33a／v25／三份底檔的 MD5；70 處在各底檔都和 v25 完全相同（兩組改動不重疊）；改完只多出這 70 處差異；
#       航段型態覆蓋（coverage_guard，對各自的 v25 版比）；官方格式檢查；不覆寫既有檔。只讀自家提交檔。
import collections, hashlib, json, os, pathlib, subprocess, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import coverage_guard as cg  # noqa: E402
T = pathlib.Path(os.environ['AICUP_WORK']); UP = pathlib.Path(__import__('os').environ.get('AICUP_UPLOAD') or pathlib.Path.home() / 'Downloads/aicup_upload')   # AICUP_WORK 底下要有 kit/
MD5 = {'v25_eoms_glob_crack1': '300658af95cf1bae189b9925c3625e5e', 'v33a_v17a_2f_noframe70': 'e19afa027f6d368109b118aebf383499',
       'pw_A2_v25_noseg1crack14': '2d5de1b69408ec46ce411a99d1a0ba24', 'pw_A3_v25_f2gray9': 'fed1b47b29a598d1ba39bf37b25e596a'}


def load(name, md5=None):
    b = (UP / name / 'submission.json').read_bytes(); h = hashlib.md5(b).hexdigest()
    if md5:
        assert h == md5, (name, h)
    return json.loads(b.decode('utf-8')), h


v25, _ = load('v25_eoms_glob_crack1', MD5['v25_eoms_glob_crack1']); v33a, _ = load('v33a_v17a_2f_noframe70', MD5['v33a_v17a_2f_noframe70'])
assert list(v25) == list(v33a) and all(len(v25[k]) == len(v33a[k]) for k in v25)
chg = [(k, j) for k in v25 for j, (a, b) in enumerate(zip(v25[k], v33a[k])) if a != b]
assert len(chg) == 70 and all(v25[k][j]['label'] == 'hotspot' and v33a[k][j]['label'] == 'solar_panel' and v25[k][j]['points'] == v33a[k][j]['points'] for k, j in chg)
kit = T / 'kit'; res = []
for base, newname in (('v30a_restore_gray58', 'v35a_v33a_restore_gray58'), ('pw_A2_v25_noseg1crack14', 'pw_A2_v33a_noseg1crack14'), ('pw_A3_v25_f2gray9', 'pw_A3_v33a_f2gray9')):
    X, hx = load(base, MD5.get(base))
    assert list(X) == list(v25) and all(len(X[k]) == len(v25[k]) for k in v25), base
    assert all(X[k][j] == v25[k][j] for k, j in chg), ('overlap with the 70', base)
    new = {k: [dict(o) for o in objs] for k, objs in X.items()}
    for k, j in chg:
        new[k][j] = dict(v33a[k][j])
    nd = sum(1 for k in X for a, b in zip(X[k], new[k]) if a != b); assert nd == 70, nd
    # 等價檢查：新檔對 v33a 的差異＝底檔對 v25 的差異（同位置、同內容）
    d1 = {(k, j): X[k][j] for k in X for j in range(len(X[k])) if X[k][j] != v25[k][j]}
    d2 = {(k, j): new[k][j] for k in X for j in range(len(X[k])) if new[k][j] != v33a[k][j]}
    assert d1 == d2, base
    lost, tab = cg.check(X, new)
    assert not lost, (base, lost)
    p = UP / newname / 'submission.json'
    assert not p.exists(), p
    p.parent.mkdir(parents=True, exist_ok=True)
    staged = p.with_suffix('.staged.json'); staged.write_bytes(json.dumps(new, ensure_ascii=False, allow_nan=False).encode('utf-8'))
    chk = subprocess.run([sys.executable, '-I', str(kit / 'make_submission.py'), '--check', str(staged), '--test-images', str(kit / 'test_images.csv')], capture_output=True, text=True)
    if chk.returncode != 0:
        staged.unlink(); raise SystemExit('official check failed ' + newname + chk.stdout[-600:])
    staged.rename(p); data = p.read_bytes()
    lab = collections.Counter(o['label'] for vv in new.values() for o in vv)
    res.append({'base': base, 'base_md5': hx, 'out': newname, 'md5': hashlib.md5(data).hexdigest(), 'diff_vs_v33a': len(d2), 'labels': dict(lab), 'coverage_changes': tab})
print(json.dumps(res, ensure_ascii=False, indent=1))
