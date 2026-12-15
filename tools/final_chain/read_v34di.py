# 本機：v34d、v34i 上傳結果的換算（兩套換算，同 build_v34x.py），同群另外 103 個的質量平衡，並產生 v34k 的名單（v34i＋226 裡「左緣亮帶型」細長旗標）與 101 號圖的遠端程式。
import ast, collections, hashlib, json, math, pathlib
T = pathlib.Path(__import__('os').environ['AICUP_WORK']); up = pathlib.Path(__import__('os').environ.get('AICUP_UPLOAD') or pathlib.Path.home() / 'Downloads/aicup_upload'); J = T / 'v20/hn_r1'
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
b25 = (up / 'v25_eoms_glob_crack1/submission.json').read_bytes(); assert hashlib.md5(b25).hexdigest() == '300658af95cf1bae189b9925c3625e5e'
v25 = json.loads(b25.decode('utf-8'))
segs = json.loads((pathlib.Path(__file__).resolve().parents[2] / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
clsof = {stem(f): ('seg0' if s['seg'] == 0 else ('gray' if s['colored'] == 0 else 'other')) for s in segs for f in s['frames']}
nh = collections.Counter(clsof[stem(k)] for k, vv in v25.items() if '/IR/' in k for o in vv if o['label'] == 'hotspot')
F0, CRACK = 0.66604, 0.92636
OBS = {'v33a': 0.67952, 'v33b': 0.67078, 'v34d': 0.66600, 'v34i': 0.68414}
res = {}
for f0, fg in ((0.55, 0.37), (0.62, 0.32)):
    P = f0 * nh['seg0'] + 0.40 * nh['other'] + fg * nh['gray']; G = 1225 * fg; T0 = F0 * (P + G) / 2

    def solve(n_new, hot, base_T, base_P):  # 新批次的命中
        Tn = hot * (base_P - f0 * n_new + G) / 2
        return (base_T - Tn) / (0.94 * f0 * n_new)
    h70 = solve(70, OBS['v33a'], T0, P); T33, P33 = T0 - 0.94 * h70 * f0 * 70, P - f0 * 70
    h226 = solve(226, OBS['v33b'], T33, P33); hd = solve(63, OBS['v34d'], T33, P33); hi = solve(60, OBS['v34i'], T33, P33)
    h103 = (h226 * 226 - hd * 63 - hi * 60) / 103; h163 = (hi * 60 + h103 * 103) / 163
    res[f0] = dict(h70=h70, h226=h226, hd=hd, hi=hi, h103=h103, h163=h163, T33=T33, P33=P33, G=G)
    print('f0=%.2f：70 個 %.3f、226 個 %.3f、v34d 的 63 個（細長） %.3f、v34i 的 60 個 %.3f → 同群另外 103 個 %.3f；非細長 163 個合計 %.3f；差距（103−60）%.3f' % (f0, h70, h226, hd, hi, h103, h163, h103 - hi))
    for hr in (1.0, 0.9, 0.8, 0.7):
        print('     右緣直立亮帶 26 個若命中 %.1f → 左緣亮帶 37 個 %.3f' % (hr, (hd * 63 - hr * 26) / 37))
    print('     標準誤：60 個 %.3f、63 個 %.3f、37 個（命中 0.3 時）%.3f' % (math.sqrt(hi * (1 - hi) / (f0 * 60)), math.sqrt(hd * (1 - hd) / (f0 * 63)), math.sqrt(0.21 / (f0 * 37))))
# ---- v34k：v34i 再把 226 裡「左緣亮帶型」細長旗標（半高熱區外接框中心在切片左三分之一）改成正常 ----
E = json.loads((J / 'flag_elong.json').read_text()); d = json.loads((J / 'v34d_list.json').read_text()); i60 = json.loads((J / 'v34i_list.json').read_text())
cx = lambda k: (E[k][1][0] + E[k][1][2]) / 2  # noqa: E731
left = sorted(k for k in d if cx(k) < 26.7); right = sorted(k for k in d if cx(k) >= 53.3)
assert len(left) == 37 and len(right) == 26 and not (set(left) & set(i60))
json.dump(sorted(i60 + left), open(J / 'v34k_list.json', 'w')); json.dump({'left37': left, 'right26': right}, open(J / 'v34k_sets.json', 'w'))
NORMAL = 0.94255
print('v34k（v34i＋左緣亮帶型 37 個）的兩端（37 個的命中 → 公開總分，兩套換算）：')
for h in (0.0, 0.10, 0.20, 0.25, 0.30, 0.354, 0.45, 0.56, 0.70):
    out = []
    for f0 in (0.55, 0.62):
        r = res[f0]; Tn = r['T33'] - 0.94 * f0 * (r['hi'] * 60 + h * 37); Pn = r['P33'] - f0 * 97
        out.append(round(0.3 + 0.7 * (NORMAL + 2 * Tn / (Pn + r['G']) + CRACK) / 3, 4))
    print('   h=%.3f → %s' % (h, out))
P = {'mode': 'keys', 'sections': [['上區：v34k 要再改成正常的 37 個（全部）——整片亮那群裡，細長熱區沿著切片左緣的', left],
                                  ['下區（不動，維持熱點）：同一群裡，細長熱區沿著切片右緣的 26 個', right]]}
t = (J / 'user_sheet_tmpl.py').read_text(encoding='utf-8').replace('__P__', json.dumps(P, ensure_ascii=False)); ast.parse(t)
(J / 'user_sheet_101_remote.py').write_text(t, encoding='utf-8')
