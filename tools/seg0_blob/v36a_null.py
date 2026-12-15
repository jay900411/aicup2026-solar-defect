# 本機：v36a（03:56 登記「4x 贏之後」那份）的組成虛無——照 build_v33a.py 的兩種算法：
#   照格：每個旗標用 11/21 格命中（CR）；批次知情：旗標若在已量的拿掉批次裡，用最後那批的實測命中，否則照格。
#   比 v33a 那次多加 v33c 的 43 個（實測 0.66～0.70，取 0.68；用聯立帳本的 atom 會員資格找成員）。
# 用法：import 後呼叫 nulls(keys)；直接執行時算整個池子（pool_v36a.json，不用任何 4x 分數）。
import json, os, pathlib, statistics
T = pathlib.Path(os.environ['AICUP_WORK']); D = T / 'v20'; J = D / 'hn_r1'
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))  # noqa: E731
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
L = load(J / 'lp_ledger_input.json'); ix = {u['name']: i for i, u in enumerate(L['uploads'])}
for a in L['atoms']:
    if a['m'][ix['v33a']] == 1 and a['m'][ix['v33c']] == 0:
        for k in a['keys']:
            last[k] = ('v33c', 0.68)


def nulls(keys):
    keys = list(keys)
    nc = [CR.get(cell_of.get(k, ''), 0.55) for k in keys]
    nb = [(last[k][1] if k in last else CR.get(cell_of.get(k, ''), 0.55)) for k in keys]
    src = {}
    for k in keys:
        n = last[k][0] if k in last else '照格'
        src[n] = src.get(n, 0) + 1
    return {'n': len(keys), 'null_cell': round(statistics.mean(nc), 3), 'null_batch': round(statistics.mean(nb), 3), 'batch_source': dict(sorted(src.items(), key=lambda x: -x[1]))}


if __name__ == '__main__':
    pool = load(J / 'pool_v36a.json')['pool']
    print('池子', json.dumps(nulls(pool), ensure_ascii=False))
    miss = [k for k in pool if k not in cell_of]
    print('池子裡沒有 11/21 格的', len(miss))
