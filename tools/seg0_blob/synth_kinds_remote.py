# 經 stdin 送到 5090（只讀）：各臂合成列的種類組成——把 key 裡的數字換成 # 後計數（看 key 命名有沒有帶種類），並列 cat 欄的值。
import collections, csv, json, pathlib, re, sys, tempfile
TMP = pathlib.Path(tempfile.gettempdir()) / 'aicup_synth'
REAL = {f'G{n:02d}' for n in range(1, 13)}
out = {}
for a in ('2f', '2gst', '2gsq', '2gsq2'):
    p = TMP / f'merged{a}_s61' / 'manifest_IR.csv'
    c = collections.Counter(); ex = {}
    for r in csv.DictReader(open(p, encoding='utf-8')):
        if r['group'] in REAL:
            continue
        pat = re.sub(r'\d+', '#', r['key'])
        k = (r['label'], r['cat'], pat[:70])
        c[k] += 1; ex.setdefault(k, r['key'][:90])
    out[a] = [[l, cat, pat, n, ex[(l, cat, pat)]] for (l, cat, pat), n in c.most_common(24)]
print(json.dumps(out, ensure_ascii=False))
