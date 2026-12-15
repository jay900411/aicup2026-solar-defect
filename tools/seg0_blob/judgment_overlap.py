# 本機（純 Python，11/29：查各模型輸出的判斷是否一致）：各模型在段 0 的判斷差多少。
#   ① 全部段 0 模組上兩兩名次相關（現行 B、1b、2r4、2f、2gsxb、4x）。
#   ② 池子 192 個（v35c 仍標熱點、帳本判定不了的格）裡，各模型「最不像熱點的 80 個」兩兩重疊幾個。
import json, os, pathlib, statistics
T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'
d = json.loads((J / 'localize_out.json').read_text(encoding='utf-8'))
keys = d['seg0_keys']; R = dict(d['seg0_ranks'])
B = json.loads((T / 'v17/fp32/test_B_fp32.json').read_text())
b = [float(B[k.split('|')[0]][k.split('|')[1]]) for k in keys]
o = sorted(range(len(b)), key=lambda i: b[i]); rb = [0.0] * len(b)
for j, i in enumerate(o):
    rb[i] = j / (len(b) - 1)
R['現行B'] = rb
names = ['現行B', '1b', '2r4', '2f', '2gsxb', '4x']


def corr(a, c):
    ma, mc = statistics.mean(a), statistics.mean(c)
    return sum((x - ma) * (y - mc) for x, y in zip(a, c)) / (sum((x - ma) ** 2 for x in a) * sum((y - mc) ** 2 for y in c)) ** 0.5


print('① 全部段 0 模組（%d 片）兩兩名次相關' % len(keys))
print('        ' + ''.join('%8s' % n for n in names))
for a in names:
    print('%-8s' % a + ''.join('%8.2f' % corr(R[a], R[c]) for c in names))
pool = json.loads((J / 'pool_v36a.json').read_text(encoding='utf-8'))['pool']
ix = {k: i for i, k in enumerate(keys)}
low = {n: set(sorted(pool, key=lambda k: R[n][ix[k]])[:80]) for n in names}
print('② 池子 192 個裡「最不像熱點的 80 個」兩兩重疊（隨機兩組 80 個的期望重疊約 %.0f）' % (80 * 80 / 192))
print('        ' + ''.join('%8s' % n for n in names))
for a in names:
    print('%-8s' % a + ''.join('%8d' % len(low[a] & low[c]) for c in names))
json.dump({n: sorted(v) for n, v in low.items()}, open(J / 'pool_low80_by_model.json', 'w'), ensure_ascii=False)
