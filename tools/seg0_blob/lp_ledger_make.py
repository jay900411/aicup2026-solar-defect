# 本機：從 lp_ledger_input.json 定義目標（atom 編號的聯集），去掉物件清單後嵌進遠端程式 lp_ledger_remote.py。
# 目標：已實測的拿掉群（檢查聯立有沒有重現已知命中）、現行 v34k 旗標依最早出現的批次、依 11/21 的格、226 群裡留著的兩型。
import collections, json, os, pathlib
J = pathlib.Path(os.environ['AICUP_WORK']) / 'v20/hn_r1'
D = json.loads((J / 'lp_ledger_input.json').read_text(encoding='utf-8'))
names = [u['name'] for u in D['uploads']]; ix = {n: i for i, n in enumerate(names)}
A = D['atoms']
m = lambda a, n: a['m'][ix[n]]  # noqa: E731
T = collections.OrderedDict()
T['檢查 v33a 拔的 70（實測 0.16～0.18）'] = [i for i, a in enumerate(A) if m(a, 'v25') and not m(a, 'v33a')]
T['檢查 v33b 多拔的 226（0.39～0.40）'] = [i for i, a in enumerate(A) if m(a, 'v33a') and not m(a, 'v33b')]
T['檢查 v33c 多拔的 43（0.66～0.70）'] = [i for i, a in enumerate(A) if m(a, 'v33a') and not m(a, 'v33c')]
T['檢查 v34i 拔的 60（0.29）'] = [i for i, a in enumerate(A) if m(a, 'v33a') and not m(a, 'v34i')]
T['檢查 左緣 37（0.30）'] = [i for i, a in enumerate(A) if m(a, 'v34i') and not m(a, 'v34k')]
T['檢查 v31c 整片亮 264（0.43～0.45）'] = [i for i, a in enumerate(A) if m(a, 'v25') and not m(a, 'v31c')]
cur = [i for i, a in enumerate(A) if m(a, 'v34k')]
T['現行全部旗標'] = cur
for org, k in collections.Counter(A[i]['origin'] for i in cur for _ in range(A[i]['n'])).most_common():
    T['現行｜最早出現 ' + org] = [i for i in cur if A[i]['origin'] == org]
for cell, k in collections.Counter(A[i]['cell'] for i in cur for _ in range(A[i]['n'])).most_common():
    T['現行｜格 ' + cell] = [i for i in cur if A[i]['cell'] == cell]
T['現行｜226 群裡的另外 103'] = [i for i in cur if not m(A[i], 'v33b') and m(A[i], 'v34d') and m(A[i], 'v34i')]
T['現行｜226 群裡的右緣 26'] = [i for i in cur if not m(A[i], 'v33b') and not m(A[i], 'v34d')]
for k, v in T.items():
    print('%-40s atom %3d 個  物件 %4d' % (k, len(v), sum(A[i]['n'] for i in v)))
imgs = sorted({f for a in A for f in a['img_map']})
iimg = {f: i for i, f in enumerate(imgs)}
img_cls = {}
for a in A:
    for f in a['img_map']:
        assert img_cls.setdefault(f, a['cls']) == a['cls']
slim = {'uploads': D['uploads'], 'images': [{'id': f, 'cls': img_cls[f]} for f in imgs],
        'atoms': [{'cls': a['cls'], 'm': a['m'], 'n': a['n'], 'imgs': [[iimg[f], c] for f, c in a['img_map'].items()]} for a in A], 'targets': T}
print('影格數（有曾被標熱點的物件）', len(imgs), dict(collections.Counter(img_cls.values())))
src = (J / 'lp_ledger_remote_tmpl.py').read_text(encoding='utf-8')
assert src.count('__DATA__') == 1
(J / 'lp_ledger_remote.py').write_text(src.replace('__DATA__', json.dumps(slim, ensure_ascii=False)), encoding='utf-8')
print('wrote lp_ledger_remote.py', (J / 'lp_ledger_remote.py').stat().st_size)
