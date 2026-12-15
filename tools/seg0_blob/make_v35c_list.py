# 本機：v35c 名單＝v34k 的 97 個（v34i 60＋左緣 37）＋226 群裡的另外 103 個（v33b 拿掉、v34d 與 v34i 都沒拿的）。
# 另外 103 個用上傳檔集合算（和聯立同一個定義），再和 hn_r1 的集合檔交叉核對。
import json, os, pathlib
J = pathlib.Path(os.environ['AICUP_WORK']) / 'v20/hn_r1'; W = pathlib.Path(__file__).resolve().parents[2]
k97 = json.loads((W / 'docs/ops/v34k_list_20261128.json').read_text(encoding='utf-8'))
L = lambda f, k: set(json.loads((J / f).read_text(encoding='utf-8'))[k])  # noqa: E731
g226 = L('v33b_sets.json', 'remove'); d63 = set(json.loads((J / 'v34d_list.json').read_text())); i60 = set(json.loads((J / 'v34i_list.json').read_text()))
o103 = g226 - d63 - i60
assert len(k97) == 97 and len(set(k97)) == 97 and len(o103) == 103, (len(k97), len(o103))
assert not (o103 & set(k97))
D = json.loads((J / 'lp_ledger_input.json').read_text(encoding='utf-8'))
names = [u['name'] for u in D['uploads']]; ix = {n: i for i, n in enumerate(names)}
lp103 = {k for a in D['atoms'] if not a['m'][ix['v33b']] and a['m'][ix['v34d']] and a['m'][ix['v34i']] and a['m'][ix['v34k']] for k in a['keys']}
print('集合檔的另外 103', len(o103), '；聯立定義', len(lp103), '；一致', o103 == lp103)
assert o103 == lp103
out = sorted(set(k97) | o103)
(J / 'v35c_list.json').write_text(json.dumps(out), encoding='utf-8'); print('v35c 名單', len(out))
