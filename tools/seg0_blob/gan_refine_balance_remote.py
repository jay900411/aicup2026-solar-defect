# 經 stdin 送到 5090：整批精修後，熱點列有 2,287／5,094（44.9%）因熱點被抹掉而改回精修前的原圖，負例則全部是精修後的圖。
#   這樣「原圖的樣子」只會出現在熱點標籤上，分類器可能學成「舊樣子＝熱點」的捷徑。
#   修法：負例也隨機挑同樣比例（44.9%）改回原圖，讓兩類裡「原圖／精修圖」的比例一樣，只剩內容和標籤有關。
#   亂數種子 20261201；改回的列記在 merged2f_s61gan/balance_restored_neg.json，DONE_REFINE 補上這一步。
import csv, json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
S, O = A / 'merged2f_s61', A / 'merged2f_s61gan'
done = json.loads((O / 'DONE_REFINE').read_text(encoding='utf-8'))
if 'balance' in done:
    raise SystemExit('already balanced')
if (A / 'arm2b_2fgan' / 'arm2b_all_s0_seg0.json').exists() or any((A / 'arm2b_2fgan').glob('*.train.log')):
    raise SystemExit('training already started on this data')
rows = list(csv.DictReader(open(S / 'manifest_IR.csv', encoding='utf-8')))
hot = [n for n, r in enumerate(rows) if r['label'] == 'hotspot']
neg = [n for n, r in enumerate(rows) if r['label'] != 'hotspot']
back_hot = set(json.loads((O / 'restored_rows.json').read_text(encoding='utf-8')))
frac = len(back_hot) / len(hot)
k = int(round(frac * len(neg)))
sel = sorted(np.random.default_rng(20261201).choice(neg, k, replace=False).tolist())
src = np.load(S / 'crops_IR.npy', mmap_mode='r'); out = np.load(O / 'crops_IR.npy', mmap_mode='r+')
for i in range(0, len(sel), 2048):
    ix = sel[i:i + 2048]
    out[ix, 0] = src[ix, 0]
out.flush()
(O / 'balance_restored_neg.json').write_text(json.dumps(sel), encoding='utf-8')
syn = sum(1 for n in sel if rows[n]['key'].startswith('synth'))
done['balance'] = {'frac': round(frac, 4), 'neg_total': len(neg), 'neg_restored': k, 'neg_restored_synth': syn, 'neg_restored_real': k - syn, 'seed': 20261201}
(O / 'DONE_REFINE').write_text(json.dumps(done), encoding='utf-8')
chk = np.load(O / 'crops_IR.npy', mmap_mode='r')
same = lambda idx: float(np.mean([np.array_equal(chk[n, 0], src[n, 0]) for n in idx]))  # noqa: E731
rs = np.random.default_rng(1)
print(json.dumps({'balance': done['balance'],
                  'check_original_frac_hot': round(same(rs.choice(hot, 400, replace=False)), 3),
                  'check_original_frac_neg': round(same(rs.choice(neg, 2000, replace=False)), 3)}, ensure_ascii=False))
