# 本機：印出聯立線性規劃的結果表（每格的命中範圍、「損益平衡−命中」範圍；>0 的下界＝拿掉一定加分）。
import json, os, pathlib
J = pathlib.Path(os.environ['AICUP_WORK']) / 'v20/hn_r1'
txt = (J / 'lp_ledger_out.json').read_text(encoding='utf-8', errors='replace')
d = json.loads(txt[txt.index('{'):])
print('rho1（時期 1 對 2 的 IoU 比）', d['rho1'])
runs = d['runs']
for r in runs:
    if 'targets' not in r:
        print(r); continue
print('%-40s %5s' % ('目標', 'n') + ''.join('  %-22s' % ('%s z=%g' % (r['conv'][:7], r['z'])) for r in runs))
for t in runs[0]['targets']:
    line = '%-40s %5d' % (t[:40], runs[0]['targets'][t]['n'])
    for r in runs:
        h = r['targets'][t]['hit_range']; dd = r['targets'][t]['breakeven_minus_hit_range']
        line += '  %5.2f～%-5.2f[%+.2f,%+.2f]' % (h[0], h[1], dd[0], dd[1])
    print(line)
for r in runs:
    print(r['conv'], 'z', r['z'], '最小鬆弛', r['min_slack'], '擬合的 G', r['G_at_fit'], 'G 可行範圍', r.get('G_range'), '有鬆弛的上傳', r['resid_nonzero'])
