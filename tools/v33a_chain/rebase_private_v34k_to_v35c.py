# 本機（11/29，#120）：私有期三份檔再組一套以 v35c 為底的版本（v33a、v34k 為底的兩套保留不動）。
# v35c＝v34k 再把 103 個段 0 熱點旗標改成正常（226 群裡另外 103 個；物件順序與座標同 v34k）。
# 檢查：v34k／v35c／三份底檔的 MD5；103 處在各底檔都和 v34k 相同（不重疊）；新檔對 v35c 的差異＝底檔對 v34k 的差異；
#       航段型態覆蓋（coverage_guard，和各自的底檔比）；文字斷崖（(標籤, 成因句) 組合不可整個消失）；官方格式檢查；不覆寫。
import collections, hashlib, json, os, pathlib, subprocess, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import coverage_guard as cg  # noqa: E402
T = pathlib.Path(os.environ['AICUP_WORK'])   # 底下要有 kit/
UP = pathlib.Path(__import__('os').environ.get('AICUP_UPLOAD') or pathlib.Path.home() / 'Downloads/aicup_upload')
MD5 = {'v34k_v34i60_plus_leftband37': 'aaceec855cd3dc967a1350bc72a11c08', 'v35c_v34k_plus_rest103': '4008aa2c306fcfdff4864c75b313e7c1',
       'v35b_v34k_restore_gray58': '56215c590620d19b7f46bdcf97348416', 'pw_A2_v34k_noseg1crack14': 'a7f1a8375614bbf2aaa374bc8b5efc64', 'pw_A3_v34k_f2gray9': '4ee059eacb139d88a0065e7bf59bc030'}


def load(name):
    b = (UP / name / 'submission.json').read_bytes(); h = hashlib.md5(b).hexdigest()
    assert h == MD5[name], (name, h)
    return json.loads(b.decode('utf-8'))


v34k, v35c = load('v34k_v34i60_plus_leftband37'), load('v35c_v34k_plus_rest103')
assert list(v34k) == list(v35c) and all(len(v34k[k]) == len(v35c[k]) for k in v34k)
chg = [(k, j) for k in v34k for j, (a, b) in enumerate(zip(v34k[k], v35c[k])) if a != b]
assert len(chg) == 103 and all(v34k[k][j]['label'] == 'hotspot' and v35c[k][j]['label'] == 'solar_panel' and v34k[k][j]['points'] == v35c[k][j]['points'] for k, j in chg)
combo = lambda o: (o['label'], o.get('reason', ''))  # noqa: E731
kit = T / 'kit'; res = []
for base, newname in (('v35b_v34k_restore_gray58', 'v35d_v35c_restore_gray58'), ('pw_A2_v34k_noseg1crack14', 'pw_A2_v35c_noseg1crack14'), ('pw_A3_v34k_f2gray9', 'pw_A3_v35c_f2gray9')):
    X = load(base)
    assert list(X) == list(v34k) and all(len(X[k]) == len(v34k[k]) for k in v34k), base
    assert all(X[k][j] == v34k[k][j] for k, j in chg), ('overlap with the 103', base)
    new = {k: [dict(o) for o in objs] for k, objs in X.items()}
    for k, j in chg:
        new[k][j] = dict(v35c[k][j])
    d1 = {(k, j): X[k][j] for k in X for j in range(len(X[k])) if X[k][j] != v34k[k][j]}
    d2 = {(k, j): new[k][j] for k in X for j in range(len(X[k])) if new[k][j] != v35c[k][j]}
    assert d1 == d2, base
    before = collections.Counter(combo(o) for vv in X.values() for o in vv if o['label'] != 'solar_panel')
    after = collections.Counter(combo(o) for vv in new.values() for o in vv if o['label'] != 'solar_panel')
    lost_text = [c for c in before if after[c] == 0]
    assert not lost_text, (base, lost_text)
    lost, tab = cg.check(X, new)   # 和自己的底檔比：103 處改動不能讓任何類別新歸零
    assert not lost, (base, lost)
    p = UP / newname / 'submission.json'
    if p.exists():   # 上一輪已寫出的檔：內容要和這次重算的完全相同才沿用
        assert p.read_bytes() == json.dumps(new, ensure_ascii=False, allow_nan=False).encode('utf-8'), ('existing file differs', p)
        data = p.read_bytes(); lab = collections.Counter(o['label'] for vv in new.values() for o in vv)
        res.append({'base': base, 'out': newname, 'md5': hashlib.md5(data).hexdigest(), 'diff_vs_v35c': len(d2), 'labels': dict(lab), 'note': 'existing, identical'}); continue
    p.parent.mkdir(parents=True, exist_ok=True)
    staged = p.with_suffix('.staged.json'); staged.write_bytes(json.dumps(new, ensure_ascii=False, allow_nan=False).encode('utf-8'))
    chk = subprocess.run([sys.executable, '-I', str(kit / 'make_submission.py'), '--check', str(staged), '--test-images', str(kit / 'test_images.csv')], capture_output=True, text=True)
    if chk.returncode != 0:
        staged.unlink(); raise SystemExit('official check failed ' + newname + chk.stdout[-600:])
    staged.rename(p); data = p.read_bytes()
    lab = collections.Counter(o['label'] for vv in new.values() for o in vv)
    res.append({'base': base, 'out': newname, 'md5': hashlib.md5(data).hexdigest(), 'diff_vs_v35c': len(d2), 'labels': dict(lab)})
print(json.dumps(res, ensure_ascii=False, indent=1))
