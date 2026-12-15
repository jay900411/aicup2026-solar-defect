# 本機：v34k 上傳結果的換算（兩套換算，同 read_v34di.py），推回右緣直立亮帶 26 個，合併 v34i＋v34k 的 97 個，
# 並列出其他群裡還留著的「左緣亮帶型」與「右緣直立亮帶型」細長旗標（看下一批能做什麼）。
import collections, hashlib, json, math, os, pathlib
T = pathlib.Path(os.environ['AICUP_WORK']); up = pathlib.Path.home() / 'Downloads/aicup_upload'; J = T / 'v20/hn_r1'
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
b25 = (up / 'v25_eoms_glob_crack1/submission.json').read_bytes(); assert hashlib.md5(b25).hexdigest() == '300658af95cf1bae189b9925c3625e5e'
v25 = json.loads(b25.decode('utf-8'))
segs = json.loads(pathlib.Path(__file__).resolve().parents[2] / 'docs/ops/test_segments.json'.read_text(encoding='utf-8'))
clsof = {stem(f): ('seg0' if s['seg'] == 0 else ('gray' if s['colored'] == 0 else 'other')) for s in segs for f in s['frames']}
nh = collections.Counter(clsof[stem(k)] for k, vv in v25.items() if '/IR/' in k for o in vv if o['label'] == 'hotspot')
F0 = 0.66604
OBS = {'v33a': 0.67952, 'v33b': 0.67078, 'v34d': 0.66600, 'v34i': 0.68414, 'v34k': 0.68688}
for f0, fg in ((0.55, 0.37), (0.62, 0.32)):
    P = f0 * nh['seg0'] + 0.40 * nh['other'] + fg * nh['gray']; G = 1225 * fg; T0 = F0 * (P + G) / 2

    def solve(n_new, hot, base_T, base_P):
        return (base_T - hot * (base_P - f0 * n_new + G) / 2) / (0.94 * f0 * n_new)
    h70 = solve(70, OBS['v33a'], T0, P); T33, P33 = T0 - 0.94 * h70 * f0 * 70, P - f0 * 70
    h226 = solve(226, OBS['v33b'], T33, P33); hd = solve(63, OBS['v34d'], T33, P33); hi = solve(60, OBS['v34i'], T33, P33)
    T34i, P34i = T33 - 0.94 * hi * f0 * 60, P33 - f0 * 60
    hk = solve(37, OBS['v34k'], T34i, P34i)
    hr = (hd * 63 - hk * 37) / 26; h103 = (h226 * 226 - hd * 63 - hi * 60) / 103
    h97 = (hi * 60 + hk * 37) / 97
    se = lambda h, n: math.sqrt(max(h * (1 - h), 0.05) / (f0 * n))  # noqa: E731
    se_r = math.sqrt((63 * se(hd, 63)) ** 2 + (37 * se(hk, 37)) ** 2) / 26
    print('f0=%.2f：v34k 的左緣亮帶 37 個 %.3f（標準誤 %.3f）→ 推回右緣直立亮帶 26 個 %.3f（標準誤約 %.2f）；左右差 %.2f' % (f0, hk, se(hk, 37), hr, se_r, hr - hk))
    print('        v34i 60 個 %.3f、同群其他非細長 103 個 %.3f；v34i＋v34k 合併 97 個 %.3f（標準誤 %.3f，離損益平衡 0.354 差 %.1f 個標準誤）' % (hi, h103, h97, se(h97, 97), (0.354 - h97) / se(h97, 97)))
# 其他群裡還留著的細長旗標，依左右分
tab = json.loads((J / 'feat_table.json').read_text()); E = json.loads((J / 'flag_elong.json').read_text())
removed = set(json.loads((J / 'v34k_list.json').read_text())) | set(json.loads((J / 'v33a_sets.json').read_text(encoding='utf-8'))['remove'])
side = lambda k: 'L' if (E[k][1][0] + E[k][1][2]) / 2 < 26.7 else ('R' if (E[k][1][0] + E[k][1][2]) / 2 >= 53.3 else 'M')  # noqa: E731
el = [k for k in tab if E[k][0] >= 3 and k not in removed]
c = collections.Counter((tab[k]['grp'], side(k), tab[k]['framed'], tab[k]['c05']) for k in el)
print('還留著的細長旗標', len(el), '；依（群, 左右, 方框, c05）：')
for key in sorted(c, key=lambda x: (x[0], x[1], x[2], x[3])):
    print('   ', key, c[key])
rm70 = set(json.loads((J / 'v33a_sets.json').read_text(encoding='utf-8'))['remove'])
print('v33a 已拔 70 個裡的細長：', collections.Counter(side(k) for k in rm70 if E[k][0] >= 3), '；右緣那幾個：', sorted(k for k in rm70 if E[k][0] >= 3 and side(k) == 'R'))
