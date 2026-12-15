# v33a（11/27）＝ v25，只把 v17_a（模板殘差，當年 158 個實測 0.411；現在仍旗標 124 個、估 0.43–0.46）裡
# 「2f 全航次三種子名次平均 <0.8 且暗環分數 <8」的 70 個段 0 熱點改成正常、拿掉成因。量測型上傳：量 2f 在這群裡有沒有判斷力。
# 文字斷崖保護（同 v29a）＋ coverage_guard；另算批次知情虛無與兩套換算下的公開顯示分數。只讀自家檔案。
import collections, hashlib, json, pathlib, subprocess, sys
T = pathlib.Path(__import__('os').environ.get('AICUP_WORK', '.') + ''); up = pathlib.Path(__import__('os').environ.get('AICUP_UPLOAD') or pathlib.Path.home() / 'Downloads/aicup_upload'); D = T / 'v20'; J = D / 'hn_r1'
OUT = up / 'v33a_v17a_2f_noframe70' / 'submission.json'
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))  # noqa: E731
b25 = (up / 'v25_eoms_glob_crack1/submission.json').read_bytes(); assert hashlib.md5(b25).hexdigest() == '300658af95cf1bae189b9925c3625e5e'
v25 = json.loads(b25.decode('utf-8')); v17 = load(up / 'v17_geoEO/submission.json')
segs = load(__import__('os').environ.get('AICUP_REPO', '.') + '/docs/ops/test_segments.json')
seg0 = {stem(f) for f in next(s for s in segs if s['seg'] == 0)['frames']}
clsof = {stem(f): ('seg0' if s['seg'] == 0 else ('gray' if s['colored'] == 0 else 'other')) for s in segs for f in s['frames']}
v5c_of = {}
for k, objs in v25.items():
    if '/IR/' not in k or stem(k) not in seg0:
        continue
    idx = {json.dumps(o['points']): i for i, o in enumerate(v17[k])}
    for j, o in enumerate(objs):
        v5c_of[(k, j)] = idx[json.dumps(o['points'])]
key = lambda kj: f'{stem(kj[0])}|{v5c_of[kj]}'  # noqa: E731
cur = [(k, j) for (k, j) in v5c_of if v25[k][j]['label'] == 'hotspot']
assert len(cur) == 1052, len(cur)
sets = load(J / 'v33a_sets.json'); want = set(sets['remove'])
rm = {kj for kj in cur if key(kj) in want}
assert len(rm) == len(want) == 70, (len(rm), len(want))
combo = lambda o: (o['label'], o.get('reason', ''))  # noqa: E731
allc = collections.Counter(combo(o) for vv in v25.values() for o in vv if o['label'] != 'solar_panel')
after = collections.Counter(combo(o) for k, vv in v25.items() for j, o in enumerate(vv) if o['label'] != 'solar_panel' and (k, j) not in rm)
lost = [c for c in allc if after[c] == 0]
assert not lost, f'文字斷崖：{lost}'
new = {k: [({'label': 'solar_panel', 'points': o['points']} if (k, j) in rm else o) for j, o in enumerate(objs)] for k, objs in v25.items()}
diff = sum(1 for k in v25 for o1, o2 in zip(v25[k], new[k]) if o1 != o2)
assert diff == len(rm) and all(len(v25[k]) == len(new[k]) for k in v25)
sys.path.insert(0, str(D)); import coverage_guard  # noqa: E402
lost_cov, table = coverage_guard.check(v25, new)
assert not lost_cov, f'coverage_guard 擋下：{lost_cov}'
# 批次知情虛無（成員若在已量拿掉批次，用最後那批命中；否則照格）
cells = load(D / 'cells_20261121.json'); cell_of = {f'{stem(f)}|{int(i)}': c for c, mem in cells.items() for f, i in mem}
CR = {'D VLM 並排最不明顯': 0.80, 'A 重演最低': 0.53, 'B 沒入群': 0.50, 'VLM-128 成員': 0.25, 'R 多張熱板子其餘（k≥4）': 0.70, 'K 少張板子其餘（k=2–3）': 0.50, 'k=1 其餘': 0.50}
last = {}
for b in sorted(load(D / 'bags_f0055.json')['bags'], key=lambda b: b['order']):
    if b['kind'] == 'remove' and b.get('rate') is not None:
        for x in b['remove']:
            fr, o = (x.split('|') if isinstance(x, str) else (x[0], x[1])); last[f'{stem(fr)}|{int(o)}'] = (b['name'], float(b['rate']))
for name, fn, rate in (('v22a', 'v22a_rm_replay150_positions.json', 0.537), ('v22b', 'v22b_rm_unlinked144_positions.json', 0.502), ('v23c', 'v23c_positions.json', 0.49),
                       ('v29a', 'v29a_positions.json', 0.62), ('v29d', 'v29d_positions.json', 0.61), ('v31c', 'v31c_positions.json', 0.44)):
    P = load(D / fn); P = (P.get('relabelled') or P.get('relabeled')) if isinstance(P, dict) else P
    for x in P:
        fr, o = (x.split('|') if isinstance(x, str) else (x[0], x[1])); last[f'{stem(fr)}|{int(o)}'] = (name, rate)
rmk = sorted(key(kj) for kj in rm)
null_cell = sum(CR.get(cell_of.get(m, ''), 0.55) for m in rmk) / len(rmk)
null_batch = sum((last[m][1] if m in last else CR.get(cell_of.get(m, ''), 0.55)) for m in rmk) / len(rmk)
nh = collections.Counter(clsof[stem(k)] for k, vv in v25.items() if '/IR/' in k for o in vv if o['label'] == 'hotspot')
F0, NORMAL, CRACK = 0.66604, 0.94169, 0.92636
total = lambda hot: 0.3 + 0.7 * (NORMAL + hot + CRACK) / 3  # noqa: E731
scen = {}
for f0, fg in ((0.55, 0.37), (0.62, 0.32)):
    P_ = f0 * nh['seg0'] + 0.40 * nh['other'] + fg * nh['gray']; G = 1225 * fg; T0 = F0 * (P_ + G) / 2; m = f0 * len(rm)
    for h in (0.13, 0.25, 0.30, 0.354, 0.43, 0.46):
        F1 = 2 * (T0 - 0.94 * h * m) / (P_ - m + G)
        scen[f'f0={f0} h={h}'] = round(total(F1), 5)
OUT.parent.mkdir(parents=True, exist_ok=True); assert not OUT.exists(), f'refusing to overwrite {OUT}'
staged = OUT.with_suffix('.staged.json'); staged.write_bytes(json.dumps(new, ensure_ascii=False, allow_nan=False).encode('utf-8'))
kit = T / 'kit'
chk = subprocess.run([sys.executable, '-I', str(kit / 'make_submission.py'), '--check', str(staged), '--test-images', str(kit / 'test_images.csv')], capture_output=True, text=True)
if chk.returncode != 0:
    staged.unlink(); raise SystemExit('official check failed\n' + chk.stdout[-2000:] + chk.stderr[-2000:])
staged.rename(OUT)
data = OUT.read_bytes()
json.dump(rmk, open(D / 'v33a_positions.json', 'w', encoding='utf-8'))
print(json.dumps({'out': str(OUT), 'md5': hashlib.md5(data).hexdigest(), 'removed': len(rm), 'null_cell': round(null_cell, 3), 'null_batch': round(null_batch, 3),
                  'in_batches': dict(collections.Counter(last[m][0] for m in rmk if m in last).most_common(8)), 'coverage_lost': lost_cov, 'scenarios_total': scen,
                  'official_check': chk.stdout.strip()[-160:]}, ensure_ascii=False, indent=1))
