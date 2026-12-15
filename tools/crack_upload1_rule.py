"""本機（上傳一 裂縫半）：照 submissions.md 12/04「上傳一 裂縫這半」登記（提交 0b09be7，早於讀分數）的規則，算否決、m57、池、C 與結論。不看任何答案。
argv：repo 根目錄、result.json。"""
import json, statistics, sys
from collections import Counter
from pathlib import Path
repo, resp = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo/'tools'))
import crack_vlm_addonly as cva
up = Path.home()/'Downloads/aicup_upload'
braw = (up/'v49b_v39a_plus_gray_vlm_add29/submission.json').read_bytes(); assert cva.sha(braw) == cva.BASE_SHA; base = json.loads(braw)
res = json.loads(resp.read_bytes()); z = res['test_all']; tc = res['test_control']['crack']; tn = res['test_control']['normal']
eo = [f'{k}|{i}' for k in sorted(base) if '/EO/' in k for i in range(len(base[k]))]
assert set(z) == set(eo), 'scores do not cover exactly the v49b EO boxes'
lab = lambda key: base[key.rsplit('|', 1)[0]][int(key.rsplit('|', 1)[1])]['label']
cur = [k for k in eo if lab(k) == 'crack']
print('v49b EO cracks', len(cur), '| test_control crack keys', len(tc), '| same set', set(tc) == set(cur),
      '| control z equals test_all z (max abs diff)', max(abs(tc[k] - z[k]) for k in tc) if set(tc) <= set(z) else None)
zc = [z[k] for k in cur]; npos = sum(v > 0 for v in zc); m57 = statistics.median(zc)
print(f'57 cracks: z>0 {npos}/{len(zc)} (veto if fewer than half) | median z (m57) {m57:.3f} | q10/q90 {sorted(zc)[len(zc)//10]:.3f}/{sorted(zc)[9*len(zc)//10]:.3f}')
veto = npos < len(zc)/2
hist, nh = cva.ever_crack(base, up, '__none__')
assert all(k in hist for k in cur), 'history does not include current cracks'
pool = [k for k in eo if lab(k) != 'crack' and k not in hist]
above = sorted((k for k in pool if z[k] > m57), key=lambda k: -z[k]); C = len(above)
print(f'history uploads read {nh} | EO boxes ever crack {len(hist)} | pool (never crack, now normal) {len(pool)} | pool z>0 {sum(z[k] > 0 for k in pool)} | C (pool z > m57) {C}')
tnz = list(tn.values()); print(f'3,000 normal control (subsample of the same pool, reference only): z>0 {sum(v > 0 for v in tnz)} | z>m57 {sum(v > m57 for v in tnz)}')
img_crack = {k.rsplit('|', 1)[0] for k in cur}
top = sorted(pool, key=lambda k: -z[k])[:15]
print('top 15 of the pool by z (key | z | image already has a v49b crack):')
for k in top: print(f'  {k} | {z[k]:.3f} | {"yes" if k.rsplit("|", 1)[0] in img_crack else "no"}')
if veto: verdict = 'VETO: fewer than half of the 57 cracks have z>0 -> no crack additions'
elif C == 0: verdict = 'C=0 -> no crack additions'
elif C <= 6: verdict = f'1<=C<=6 -> add all {C} (adds only)'
else: verdict = f'C={C} > 6 -> no crack additions'
print('VERDICT', verdict)
if 1 <= C <= 6 and not veto:
    print('additions split: image already has a v49b crack', sum(k.rsplit('|', 1)[0] in img_crack for k in above), '| image without', sum(k.rsplit('|', 1)[0] not in img_crack for k in above))
