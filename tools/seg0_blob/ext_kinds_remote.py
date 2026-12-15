# 經 stdin 送到 5090（只讀）：2gsxb 訓練清單（merged2gsx_native）裡合成列的種類組成——key 最後一段（種類名，數字換成 #）× 標籤。
import collections, csv, json, pathlib, re, sys
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs/synth_keep/aicup_synth'
REAL = {'G%02d' % n for n in range(1, 13)}
rows = list(csv.DictReader(open(A / 'merged2gsx_native' / 'manifest_IR.csv', encoding='utf-8')))
c = collections.Counter()
for r in rows:
    if r['group'] in REAL:
        continue
    kind = re.sub(r'\d+', '#', r['key'].split('/')[-1])
    c[(kind, r['label'])] += 1
print(json.dumps(sorted([[k, l, n] for (k, l), n in c.items()], key=lambda x: -x[2]), ensure_ascii=False))
