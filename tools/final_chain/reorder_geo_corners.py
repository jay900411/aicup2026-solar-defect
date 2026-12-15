# 本機：把幾何檔（old＝orig/hyb、new＝ens2flip/hyb）每個物件的角點順序，重排成和底版提交檔相同的順序（試 4 種循環×2 種方向，
# 取和底版逐點最大差最小的那個；同一個重排也套到 new）。不改任何座標值，只改順序；之後仍由 compose_geometry.py 做 ≤0.051 的逐點核對。
import json, sys
base_p, geo_p, out_p = sys.argv[1:4]
sub = json.load(open(base_p, encoding='utf-8')); geo = json.load(open(geo_p, encoding='utf-8'))


def perms():
    for rev in (False, True):
        for s in range(4):
            idx = list(range(4))[::-1] if rev else list(range(4))
            yield idx[s:] + idx[:s]


out, worst = {}, 0.0
for k, d in geo.items():
    objs = sub[k]
    if len(objs) != len(d['old']):
        raise SystemExit(f'{k}: object count differs')
    o2, n2 = [], []
    for i, (qo, qn) in enumerate(zip(d['old'], d['new'])):
        qs = objs[i]['points']
        if len(qo) != 4 or len(qs) != 4 or len(qn) != 4:
            o2.append(qo); n2.append(qn); continue
        best = min(perms(), key=lambda p: max(abs(qo[p[j]][0] - qs[j][0]) + abs(qo[p[j]][1] - qs[j][1]) for j in range(4)))
        o2.append([qo[j] for j in best]); n2.append([qn[j] for j in best])
        worst = max(worst, max(max(abs(o2[-1][j][0] - qs[j][0]), abs(o2[-1][j][1] - qs[j][1])) for j in range(4)))
    out[k] = {'old': o2, 'new': n2}
json.dump(out, open(out_p, 'w', encoding='utf-8'))
print('images', len(out), 'worst_coord_diff_after_reorder', round(worst, 4))
