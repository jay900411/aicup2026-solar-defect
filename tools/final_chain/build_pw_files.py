# 私有榜開放期「會顯示私有分數」那套的第 2、3 份（11/25），都以 v25 為底：
#   A2＝段 1 的 14 個裂縫改正常（位置取 v24a 對 f1_bundle 的差異）；A3＝段 1 同型灰階 9 個熱點改正常（位置取 f2_bundle 對 f1_bundle 的差異）。
# v25 與 f1_bundle 的物件順序相同（v25 只改了 EO 框座標、加 test_471:20 裂縫），所以用（影像、物件序號）對位，並核對標籤。
# 文字斷崖保護：任何（標籤、成因）組合都不能被拿光。官方格式檢查、MD5。只讀自家提交檔。
import collections, hashlib, json, pathlib, subprocess, sys
T = pathlib.Path(__import__('os').environ['AICUP_WORK']); up = pathlib.Path(__import__('os').environ.get('AICUP_UPLOAD') or pathlib.Path.home() / 'Downloads/aicup_upload')
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))  # noqa: E731
b25 = (up/'v25_eoms_glob_crack1/submission.json').read_bytes(); assert hashlib.md5(b25).hexdigest() == '300658af95cf1bae189b9925c3625e5e'
v25 = json.loads(b25.decode('utf-8'))
f1 = load(T/'final/f1_bundle/submission.json'); v24a = load(up/'v24a_bundle_seg1crack/submission.json'); f2 = load(T/'final/f2_bundle/submission.json')
assert hashlib.md5((T/'final/f1_bundle/submission.json').read_bytes()).hexdigest() == '2edfe9e57b0aecedb667ff434430ccfa'
assert hashlib.md5((T/'final/f2_bundle/submission.json').read_bytes()).hexdigest() == 'dec1baa96a1dc4b35af86ab281c775b1'
def diff(a, b):
    out = []
    for k in a:
        assert len(a[k]) == len(b[k]), k
        for j, (x, y) in enumerate(zip(a[k], b[k])):
            if x != y:
                out.append((k, j, x['label'], y['label']))
    return out
d_crack = diff(f1, v24a); d_gray = diff(f1, f2)
print('v24a 對 f1：', len(d_crack), collections.Counter((x[2], x[3]) for x in d_crack))
print('f2 對 f1：', len(d_gray), collections.Counter((x[2], x[3]) for x in d_gray))
assert len(d_crack) == 14 and all(x[2] == 'crack' and x[3] == 'solar_panel' for x in d_crack)
assert len(d_gray) == 9 and all(x[2] == 'hotspot' and x[3] == 'solar_panel' for x in d_gray)
for k in v25:
    assert len(v25[k]) == len(f1[k]), k
combo = lambda o: (o['label'], o.get('reason', ''))  # noqa: E731
def build(changes, want):
    new = {k: [dict(o) for o in objs] for k, objs in v25.items()}
    for k, j, a, b in changes:
        o = v25[k][j]
        assert o['label'] == want, (k, j, o['label'])
        new[k][j] = {'label': 'solar_panel', 'points': o['points']}
    before = collections.Counter(combo(o) for vv in v25.values() for o in vv if o['label'] != 'solar_panel')
    after = collections.Counter(combo(o) for vv in new.values() for o in vv if o['label'] != 'solar_panel')
    lost = [c for c in before if after[c] == 0]
    assert not lost, lost
    return new, {c[1][:14]: (before[c], after[c]) for c in before if before[c] != after[c]}
kit = T/'kit'
for name, changes, want in (('pw_A2_v25_noseg1crack14', d_crack, 'crack'), ('pw_A3_v25_f2gray9', d_gray, 'hotspot')):
    new, chg = build(changes, want)
    p = up/name/'submission.json'
    assert not p.exists(), p
    p.parent.mkdir(parents=True, exist_ok=True)
    staged = p.with_suffix('.staged.json'); staged.write_bytes(json.dumps(new, ensure_ascii=False, allow_nan=False).encode('utf-8'))
    chk = subprocess.run([sys.executable, '-I', str(kit/'make_submission.py'), '--check', str(staged), '--test-images', str(kit/'test_images.csv')],
                         capture_output=True, text=True)
    if chk.returncode != 0:
        staged.unlink(); raise SystemExit('official check failed ' + name + chk.stdout[-800:])
    staged.rename(p); data = p.read_bytes()
    labels = collections.Counter(o['label'] for vv in new.values() for o in vv)
    print(json.dumps({'file': name, 'bytes': len(data), 'md5': hashlib.md5(data).hexdigest(), 'labels': dict(labels),
                      'reason_counts_changed': chg}, ensure_ascii=False))
