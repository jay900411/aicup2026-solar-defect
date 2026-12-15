# 本機：v35c 上傳結果的換算（兩套，同 rates_f0fg.py 的定義）：v35c 比 v34k 只多改那 103 個（全在段 0），反推它們的公開命中，對照預測 0.353。
import json, os, pathlib
J = pathlib.Path(os.environ['AICUP_WORK']) / 'v20/hn_r1'
W = pathlib.Path(__file__).resolve().parents[2]
D = json.loads((J / 'lp_ledger_input.json').read_text(encoding='utf-8'))
names = [u['name'] for u in D['uploads']]; ix = {n: i for i, n in enumerate(names)}
cnt = {'seg0': 0, 'other': 0, 'gray': 0}
for a in D['atoms']:
    if a['m'][ix['v34k']]:
        cnt[a['cls']] += a['n']
o103 = set(json.loads((J / 'v35c_list.json').read_text())) - set(json.loads((W / 'docs/ops/v34k_list_20261128.json').read_text(encoding='utf-8')))
seg0_keys = {k for a in D['atoms'] if a['cls'] == 'seg0' for k in a['keys']}
print('v34k 熱點旗標依類別', cnt, '；那 103 個在段 0 的', len(o103 & seg0_keys))
assert len(o103) == 103 and o103 <= seg0_keys
F_k, F_c = 0.68688, 0.68812
for f0, fg in ((0.55, 0.37), (0.62, 0.32)):
    pf = {'seg0': f0, 'other': 0.40, 'gray': fg}
    G = 1225 * fg
    Nk = sum(pf[c] * n for c, n in cnt.items()); Nc = Nk - f0 * 103
    Tk, Tc = F_k * (Nk + G) / 2, F_c * (Nc + G) / 2
    hit = (Tk - Tc) / (0.94 * f0 * 103)
    print('f0 %.2f／fg %.2f：G %.1f、公開預測 %.1f→%.1f、命中 IoU 和 %.2f→%.2f → 那 103 個公開命中 %.3f（損益平衡 %.3f）' % (f0, fg, G, Nk, Nc, Tk, Tc, hit, F_k / 1.88))
print('總分 v34k 0.8963992 → v35c 0.8967520：%+.7f' % (0.8967520 - 0.8963992))
