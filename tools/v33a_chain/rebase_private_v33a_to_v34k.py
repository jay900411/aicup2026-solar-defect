# 本機（11/28 深夜，#120）：私有期三份檔另組一套以 v34k 為底的版本（原本 v33a 為底的那套保留不動）。
# v34k＝v33a 再把 97 個段 0 熱點旗標改成正常（v34i 的 60 個＋左緣亮帶 37 個；物件順序與座標同 v33a）。
# 檢查：v33a／v34k／三份底檔的 MD5；97 處在各底檔都和 v33a 相同（不重疊）；新檔對 v34k 的差異＝底檔對 v33a 的差異；
#       航段型態覆蓋（coverage_guard，對 v25 比）；文字斷崖（(標籤, 成因句) 組合不可整個消失）；官方格式檢查；不覆寫。
import collections, hashlib, json, os, pathlib, subprocess, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import coverage_guard as cg  # noqa: E402
T = pathlib.Path(os.environ['AICUP_WORK'])   # 底下要有 kit/
UP = pathlib.Path(__import__('os').environ.get('AICUP_UPLOAD') or pathlib.Path.home() / 'Downloads/aicup_upload')
MD5 = {'v25_eoms_glob_crack1': '300658af95cf1bae189b9925c3625e5e', 'v33a_v17a_2f_noframe70': 'e19afa027f6d368109b118aebf383499', 'v34k_v34i60_plus_leftband37': 'aaceec855cd3dc967a1350bc72a11c08',
       'v35a_v33a_restore_gray58': 'c02a282c53c0def6b3dc8a96332981a1', 'pw_A2_v33a_noseg1crack14': '7161d132b1f7d9322b7dd369486f8bd3', 'pw_A3_v33a_f2gray9': 'a3516b42b03c5c4d6dee37454790ddb0'}


def load(name):
    b = (UP / name / 'submission.json').read_bytes(); h = hashlib.md5(b).hexdigest()
    assert h == MD5[name], (name, h)
    return json.loads(b.decode('utf-8'))


v25, v33a, v34k = load('v25_eoms_glob_crack1'), load('v33a_v17a_2f_noframe70'), load('v34k_v34i60_plus_leftband37')
assert list(v33a) == list(v34k) and all(len(v33a[k]) == len(v34k[k]) for k in v33a)
chg = [(k, j) for k in v33a for j, (a, b) in enumerate(zip(v33a[k], v34k[k])) if a != b]
assert len(chg) == 97 and all(v33a[k][j]['label'] == 'hotspot' and v34k[k][j]['label'] == 'solar_panel' and v33a[k][j]['points'] == v34k[k][j]['points'] for k, j in chg)
combo = lambda o: (o['label'], o.get('reason', ''))  # noqa: E731
kit = T / 'kit'; res = []
for base, newname in (('v35a_v33a_restore_gray58', 'v35b_v34k_restore_gray58'), ('pw_A2_v33a_noseg1crack14', 'pw_A2_v34k_noseg1crack14'), ('pw_A3_v33a_f2gray9', 'pw_A3_v34k_f2gray9')):
    X = load(base)
    assert list(X) == list(v33a) and all(len(X[k]) == len(v33a[k]) for k in v33a), base
    assert all(X[k][j] == v33a[k][j] for k, j in chg), ('overlap with the 97', base)
    new = {k: [dict(o) for o in objs] for k, objs in X.items()}
    for k, j in chg:
        new[k][j] = dict(v34k[k][j])
    d1 = {(k, j): X[k][j] for k in X for j in range(len(X[k])) if X[k][j] != v33a[k][j]}
    d2 = {(k, j): new[k][j] for k in X for j in range(len(X[k])) if new[k][j] != v34k[k][j]}
    assert d1 == d2, base
    before = collections.Counter(combo(o) for vv in X.values() for o in vv if o['label'] != 'solar_panel')
    after = collections.Counter(combo(o) for vv in new.values() for o in vv if o['label'] != 'solar_panel')
    lost_text = [c for c in before if after[c] == 0]
    assert not lost_text, (base, lost_text)
    lost, tab = cg.check(X, new)   # 和自己的底檔比：97 處改動不能讓任何類別新歸零（pw_A2 刻意拿掉的段 1 裂縫，在底檔就已經是 0）
    assert not lost, (base, lost)
    p = UP / newname / 'submission.json'
    if p.exists():   # 上一輪已寫出的檔：內容要和這次重算的完全相同才沿用
        assert p.read_bytes() == json.dumps(new, ensure_ascii=False, allow_nan=False).encode('utf-8'), ('existing file differs', p)
        data = p.read_bytes(); lab = collections.Counter(o['label'] for vv in new.values() for o in vv)
        res.append({'base': base, 'out': newname, 'md5': hashlib.md5(data).hexdigest(), 'diff_vs_v34k': len(d2), 'labels': dict(lab), 'note': 'existing, identical'}); continue
    p.parent.mkdir(parents=True, exist_ok=True)
    staged = p.with_suffix('.staged.json'); staged.write_bytes(json.dumps(new, ensure_ascii=False, allow_nan=False).encode('utf-8'))
    chk = subprocess.run([sys.executable, '-I', str(kit / 'make_submission.py'), '--check', str(staged), '--test-images', str(kit / 'test_images.csv')], capture_output=True, text=True)
    if chk.returncode != 0:
        staged.unlink(); raise SystemExit('official check failed ' + newname + chk.stdout[-600:])
    staged.rename(p); data = p.read_bytes()
    lab = collections.Counter(o['label'] for vv in new.values() for o in vv)
    res.append({'base': base, 'out': newname, 'md5': hashlib.md5(data).hexdigest(), 'diff_vs_v34k': len(d2), 'labels': dict(lab)})
print(json.dumps(res, ensure_ascii=False, indent=1))
