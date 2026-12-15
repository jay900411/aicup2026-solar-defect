# 經 stdin 送到 5090（寫 C: 暫存 aicup_synth/merged2gsx_native、merged2gsx_s61；不訓練）：組臂 2gsx 的訓練切片。
# 2gsx＝2gsq2 只改一項：長條正負例從舊畫法（pos_substring）換成 2gst 那套（pos_st／neg_st）。
# 做法：取 merged2gst 的全部列，拿掉 2f 的帶框亮格成對（pos_V#／neg_V#），加上 merged2gsq2 的方塊成對（pos_sq2／neg_sq2）。
# native 與 s61 兩套逐列對齊（--sim-crops 靠列號對應），兩套用同一份列選取；先檢查來源兩套的 key／obj 逐列相同。已存在就拒絕。
import csv, json, pathlib, re, sys, tempfile
import numpy as np
A = pathlib.Path(tempfile.gettempdir()) / 'aicup_synth'
REAL = {f'G{n:02d}' for n in range(1, 13)}


def man(d):
    with open(d / 'manifest_IR.csv', encoding='utf-8') as f:
        rd = csv.DictReader(f); rows = list(rd); return rows, rd.fieldnames


out_dirs = [A / 'merged2gsx_native', A / 'merged2gsx_s61']
for d in out_dirs:
    if d.exists():
        raise SystemExit('exists: ' + d.name)
info = {}
sel = None
for scale, outd in zip(('native', 's61'), out_dirs):
    st, fields = man(A / f'merged2gst_{scale}'); sq, _ = man(A / f'merged2gsq2_{scale}')
    keep_st = [r for r in st if not re.search(r'/(pos|neg)_V\d', r['key'])]
    add_sq = [r for r in sq if re.search(r'/(pos|neg)_sq\d', r['key'])]
    plan = [('st', int(r['idx'])) for r in keep_st] + [('sq', int(r['idx'])) for r in add_sq]
    keys = [(r['key'], r['obj'], r['label']) for r in keep_st + add_sq]
    if sel is None:
        sel = (plan, keys)
    else:
        assert plan == sel[0] and keys == sel[1], 'native 與 s61 的列選取不一致'
    a_st = np.load(A / f'merged2gst_{scale}' / 'crops_IR.npy', mmap_mode='r'); a_sq = np.load(A / f'merged2gsq2_{scale}' / 'crops_IR.npy', mmap_mode='r')
    assert a_st.shape[1:] == a_sq.shape[1:] and a_st.dtype == a_sq.dtype
    outd.mkdir(parents=True)
    arr = np.lib.format.open_memmap(str(outd / 'crops_IR.npy'), mode='w+', dtype=a_st.dtype, shape=(len(plan),) + a_st.shape[1:])
    rows_out = []
    for i, ((src, idx), r) in enumerate(zip(plan, keep_st + add_sq)):
        arr[i] = (a_st if src == 'st' else a_sq)[idx]
        rr = dict(r); rr['idx'] = i; rows_out.append(rr)
    arr.flush(); del arr
    with open(outd / 'manifest_IR.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows_out)
    import collections
    c = collections.Counter((r['label'], re.sub(r'\d+', '#', r['key'].split('/')[-1])) for r in rows_out if r['group'] not in REAL)
    info[scale] = {'rows': len(rows_out), 'real': sum(r['group'] in REAL for r in rows_out), 'synth': {f'{l}|{k}': n for (l, k), n in sorted(c.items())},
                   'dropped_V': len(st) - len(keep_st), 'added_sq2': len(add_sq)}
(A / 'DONE_SYNTH_2gsx').write_text('merged from 2gst (minus V pairs) + 2gsq2 sq pairs', encoding='utf-8')
print(json.dumps(info, ensure_ascii=False))
