# 通用組檔（11/28）：v33a（v25 拔掉 70 個）再把一份名單的段 0 熱點旗標改成正常。
# 用法：python3 -I build_v34x.py <輸出資料夾名> <名單 JSON（key 清單）> [--dry]
# 檢查：v25 MD5、名單全在現行旗標且不和 v33a 的 70 個重疊、文字斷崖、coverage_guard、官方格式；不覆寫。
# 換算：兩套（f0 0.55／fg 0.37 與 f0 0.62／fg 0.32），v33a 那 70 個固定在各自換算出的命中，新批次給一串 h；先用 v33a／v33b／v33c 三個已知結果檢查換算自洽。
import os
import collections, hashlib, json, pathlib, subprocess, sys
T = pathlib.Path(os.environ['AICUP_WORK']); up = pathlib.Path(__import__('os').environ.get('AICUP_UPLOAD') or pathlib.Path.home() / 'Downloads/aicup_upload'); D = T / 'v20'; J = D / 'hn_r1'
name, listfile = sys.argv[1], sys.argv[2]; dry = '--dry' in sys.argv
OUT = up / name / 'submission.json'
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))  # noqa: E731
b25 = (up / 'v25_eoms_glob_crack1/submission.json').read_bytes(); assert hashlib.md5(b25).hexdigest() == '300658af95cf1bae189b9925c3625e5e'
v25 = json.loads(b25.decode('utf-8')); v17 = load(up / 'v17_geoEO/submission.json')
segs = load(pathlib.Path(__file__).resolve().parents[2] / 'docs/ops/test_segments.json')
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
rm70 = set(load(J / 'v33a_sets.json')['remove']); extra = set(load(listfile))
assert len(rm70) == 70 and not (rm70 & extra), ('overlap with the 70', len(rm70 & extra))
want = rm70 | extra
rm = {kj for kj in cur if key(kj) in want}
assert len(rm) == len(want), (len(rm), len(want))
combo = lambda o: (o['label'], o.get('reason', ''))  # noqa: E731
allc = collections.Counter(combo(o) for vv in v25.values() for o in vv if o['label'] != 'solar_panel')
after = collections.Counter(combo(o) for k, vv in v25.items() for j, o in enumerate(vv) if o['label'] != 'solar_panel' and (k, j) not in rm)
lost = [c for c in allc if after[c] == 0]
assert not lost, f'文字斷崖：{lost}'
new = {k: [({'label': 'solar_panel', 'points': o['points']} if (k, j) in rm else o) for j, o in enumerate(objs)] for k, objs in v25.items()}
diff = sum(1 for k in v25 for o1, o2 in zip(v25[k], new[k]) if o1 != o2)
assert diff == len(rm) and all(len(v25[k]) == len(new[k]) for k in v25)
# v33a 本身要和已上傳的 v33a 檔一致（70 處相同）
v33a = json.loads((up / 'v33a_v17a_2f_noframe70/submission.json').read_bytes().decode('utf-8'))
d_vs_33a = sum(1 for k in v25 for o1, o2 in zip(v33a[k], new[k]) if o1 != o2)
assert d_vs_33a == len(extra), (d_vs_33a, len(extra))
sys.path.insert(0, str(D)); import coverage_guard  # noqa: E402
lost_cov, table = coverage_guard.check(v25, new)
assert not lost_cov, f'coverage_guard 擋下：{lost_cov}'
nh = collections.Counter(clsof[stem(k)] for k, vv in v25.items() if '/IR/' in k for o in vv if o['label'] == 'hotspot')
F0, CRACK = 0.66604, 0.92636
total = lambda hot, normal: 0.3 + 0.7 * (normal + hot + CRACK) / 3  # noqa: E731


def hot_f1(f0, fg, batches):  # batches: [(個數, 命中)]
    P_ = f0 * nh['seg0'] + 0.40 * nh['other'] + fg * nh['gray']; G = 1225 * fg; T0 = F0 * (P_ + G) / 2
    return 2 * (T0 - sum(0.94 * h * f0 * n for n, h in batches)) / (P_ - sum(f0 * n for n, h in batches) + G)


SETS = ((0.55, 0.37, 0.158), (0.62, 0.32, 0.179))
chk = {}
for f0, fg, h70 in SETS:  # 自洽檢查：三個已知結果
    chk[f'f0={f0}'] = {'v33a hot（實測 0.67952）': round(hot_f1(f0, fg, [(70, h70)]), 5),
                       'v33b hot（實測 0.67078）': round(hot_f1(f0, fg, [(70, h70), (226, 0.396 if f0 == 0.55 else 0.392)]), 5),
                       'v33c hot（實測 0.66491）': round(hot_f1(f0, fg, [(70, h70), (43, 0.700 if f0 == 0.55 else 0.662)]), 5)}
scen = {}
for h in (0.0, 0.10, 0.17, 0.25, 0.354, 0.39, 0.50, 0.60, 0.70):
    scen[f'h={h}'] = [round(total(hot_f1(f0, fg, [(70, h70), (len(extra), h)]), 0.94226), 4) for f0, fg, h70 in SETS]
res = {'name': name, 'extra': len(extra), 'removed_total': len(rm), 'conversion_check': chk, 'scenarios_total(f0=0.55, f0=0.62)': scen, 'coverage_lost': lost_cov,
       'frames': len({k.split('|')[0] for k in extra})}
if not dry:
    OUT.parent.mkdir(parents=True, exist_ok=True); assert not OUT.exists(), f'refusing to overwrite {OUT}'
    staged = OUT.with_suffix('.staged.json'); staged.write_bytes(json.dumps(new, ensure_ascii=False, allow_nan=False).encode('utf-8'))
    kit = T / 'kit'
    c = subprocess.run([sys.executable, '-I', str(kit / 'make_submission.py'), '--check', str(staged), '--test-images', str(kit / 'test_images.csv')], capture_output=True, text=True)
    if c.returncode != 0:
        staged.unlink(); raise SystemExit('official check failed\n' + c.stdout[-2000:] + c.stderr[-2000:])
    staged.rename(OUT); data = OUT.read_bytes()
    lab = collections.Counter(o['label'] for vv in new.values() for o in vv)
    res.update({'out': str(OUT), 'md5': hashlib.md5(data).hexdigest(), 'labels': dict(lab), 'official_check': c.stdout.strip()[-160:]})
print(json.dumps(res, ensure_ascii=False, indent=1))
