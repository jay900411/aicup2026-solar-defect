# 本機（11/29 03:56 登記的「4x 贏之後」那份的池子；不讀任何 4x 分數）：從 lp_ledger_input.json 的 atom 組池子。
#   v35c 的熱點旗標＝v34k 的旗標扣掉「226 群裡的另外 103」（不在 v33b、在 v34d、在 v34i）。
#   池子＝v35c 旗標裡，11/21 格屬於 K／B／A／k=1 其餘／VLM-128 成員（聯立帳本判定不了的格），
#         扣掉一定要留的：最早出現在 v5c 的、226 群裡的右緣 26（不在 v33b、不在 v34d）；格 R、D、C 本來就不在上面那幾格。
import collections, json, os, pathlib
J = pathlib.Path(os.environ['AICUP_WORK']) / 'v20/hn_r1'
D = json.loads((J / 'lp_ledger_input.json').read_text(encoding='utf-8'))
names = [u['name'] for u in D['uploads']]; ix = {n: i for i, n in enumerate(names)}
A = D['atoms']
m = lambda a, n: a['m'][ix[n]] == 1  # noqa: E731
cur = [a for a in A if m(a, 'v34k')]
o103 = [a for a in cur if not m(a, 'v33b') and m(a, 'v34d') and m(a, 'v34i')]
r26 = [a for a in cur if not m(a, 'v33b') and not m(a, 'v34d')]
v35c = [a for a in cur if a not in o103]
print('v34k 旗標', sum(a['n'] for a in cur), '；另外 103：', sum(a['n'] for a in o103), '；v35c 旗標', sum(a['n'] for a in v35c), '；右緣 26：', sum(a['n'] for a in r26))
cellnames = collections.Counter()
for a in v35c:
    cellnames[(a['cell'], a['cls'])] += a['n']
print('v35c 旗標的格 × 類別：')
for (c, k), n in cellnames.most_common():
    print('   %-26s %-6s %4d' % (c, k, n))
POOL_CELLS = [c for c in {a['cell'] for a in v35c} if c.split(' ')[0] in ('K', 'B', 'A', 'k=1') or c.startswith('VLM-128')]
print('池子用的格：', POOL_CELLS)
pool_atoms = [a for a in v35c if a['cell'] in POOL_CELLS and a['origin'] != 'v5c' and a not in r26]
keys = sorted(k for a in pool_atoms for k in a['keys'])
by = collections.Counter((a['cell'], a['cls'], a['origin']) for a in pool_atoms for _ in range(a['n']))
print('池子', len(keys), '個；格 × 類別 × 最早出現：')
for (c, k, o), n in by.most_common():
    print('   %-26s %-6s %-22s %4d' % (c, k, o, n))
excl = collections.Counter()
for a in v35c:
    if a['cell'] in POOL_CELLS:
        if a['origin'] == 'v5c':
            excl['最早出現 v5c'] += a['n']
        elif a in r26:
            excl['右緣 26'] += a['n']
print('同格但排除：', dict(excl))
json.dump({'pool': keys, 'cells': POOL_CELLS, 'note': 'v35c 旗標 ∩ 格 K/B/A/k=1/VLM-128，扣掉最早出現 v5c 與右緣 26；03:56 登記'},
          open(J / 'pool_v36a.json', 'w'), ensure_ascii=False)
print('wrote pool_v36a.json')
