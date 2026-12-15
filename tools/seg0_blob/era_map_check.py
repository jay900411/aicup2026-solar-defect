# 本機：v5c（時期 1）和 v13_geoB（時期 2）同編號 IR 物件的質心差分布，確認編號對應的是同一片模組。
import json, math, pathlib
up = pathlib.Path.home() / 'Downloads/aicup_upload'
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
ld = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))  # noqa: E731
a = {stem(k): v for k, v in ld(up / 'v5c/submission.json').items() if '/IR/' in k}
b = {stem(k): v for k, v in ld(up / 'v13_geoB/submission.json').items() if '/IR/' in k}


def cent(o):
    xs = [p[0] for p in o['points']]; ys = [p[1] for p in o['points']]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def size(o):
    xs = [p[0] for p in o['points']]; ys = [p[1] for p in o['points']]
    return max(xs) - min(xs), max(ys) - min(ys)


d = []
for f in a:
    for i, (oa, ob) in enumerate(zip(a[f], b[f])):
        (x1, y1), (x2, y2) = cent(oa), cent(ob)
        d.append((math.hypot(x1 - x2, y1 - y2), f, i, size(oa), oa['label'], ob['label']))
d.sort(reverse=True)
print('物件數', len(d), '質心差 >1 px', sum(x[0] > 1 for x in d), '>3 px', sum(x[0] > 3 for x in d), '>6 px', sum(x[0] > 6 for x in d))
for x in d[:8]:
    print('  %.1f px %s|%d 尺寸 %.0fx%.0f 標籤 %s→%s' % (x[0], x[1], x[2], x[3][0], x[3][1], x[4], x[5]))
# 最近鄰檢查：時期 2 的同編號是不是時期 1 那片的最近鄰
mis = 0
for f in a:
    cb = [cent(o) for o in b[f]]
    for i, oa in enumerate(a[f]):
        x1, y1 = cent(oa)
        j = min(range(len(cb)), key=lambda j: math.hypot(cb[j][0] - x1, cb[j][1] - y1))
        mis += j != i
print('同編號不是最近鄰的物件', mis)
