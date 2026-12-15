"""組檔的航段覆蓋檢查（2026-11-25）。

官方文字分依「真值的成因類別」、按位置配對；評分子集裡任一類別一個都沒配上，F1_TEXT 就是 0。
訓練集的成因類別跟著航次走，所以「我們自己的（標籤、成因句）組合還在」不能保護這件事。
這裡改看兩種鍵，改動前有異常預測、改動後變 0 的一律回報（除非列在 allow）：
  ('type', 航段型態, 模態, 標籤)：航段型態＝test_segments.json 裡最近訓練航次投票的第一名；
  ('seg', 航段編號, 模態, 標籤)：只算張數 ≥ big 的大航段。
另附純 Python 的凸多邊形 IoU（組檔時對應不同版本的框用）。只用標準函式庫。
"""
import collections
import json
from pathlib import PurePosixPath

ANOMALY = ('hotspot', 'crack')


class Segments:
    def __init__(self, segs):
        self.seg_of, self.type_of, self.nfr = {}, {}, {}
        for s in segs:
            fr = s['frames'] if isinstance(s['frames'], list) else json.loads(s['frames'].replace("'", '"'))
            for x in fr:
                self.seg_of[str(x)] = s['seg']
            votes = s.get('nn_votes') or []
            self.type_of[s['seg']] = votes[0][0] if votes else '?'
            self.nfr[s['seg']] = len(fr)

    @classmethod
    def from_file(cls, path):
        with open(path, encoding='utf-8') as f:
            return cls(json.load(f))


def keys(sub, segs, big=10):
    c = collections.Counter()
    for k, objs in sub.items():
        sg = segs.seg_of.get(PurePosixPath(k).stem)
        mod = 'IR' if '/IR/' in k else 'EO'
        for o in objs:
            if o.get('label') in ANOMALY:
                c[('type', segs.type_of.get(sg, '?'), mod, o['label'])] += 1
                if sg is not None and segs.nfr.get(sg, 0) >= big:
                    c[('seg', sg, mod, o['label'])] += 1
    return c


def check(before, after, segs, allow=(), big=10):
    """回傳 (lost, table)。lost：改動前 >0、改動後 0、且不在 allow 的鍵；table：有變化的鍵 → (前, 後)。"""
    b, a = keys(before, segs, big), keys(after, segs, big)
    allow = {tuple(x) for x in allow}
    lost = sorted((k for k in b if b[k] > 0 and a.get(k, 0) == 0 and k not in allow), key=str)
    table = {k: (b.get(k, 0), a.get(k, 0)) for k in sorted(set(b) | set(a), key=str) if b.get(k, 0) != a.get(k, 0)}
    return lost, table


def big_drops(table, frac=0.8):
    """沒有歸零、但減少超過 frac 的鍵（例如只留 1 個），當警告列出。"""
    return [k for k, (b, a) in table.items() if b > 0 and 0 < a <= (1 - frac) * b]


def _signed(p):
    return sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p))) / 2


def _clip(subj, clip):
    out = subj
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        inp, out = out, []
        if not inp:
            break

        def side(q):
            return (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0])
        for j in range(len(inp)):
            cur, prev = inp[j], inp[j - 1]
            sc, sp = side(cur), side(prev)
            if sc >= 0:
                if sp < 0:
                    t = sp / (sp - sc)
                    out.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
                out.append(cur)
            elif sp >= 0:
                t = sp / (sp - sc)
                out.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
    return out


def iou(p, q):
    """兩個凸多邊形（點的順序不拘方向）的 IoU。"""
    p = [tuple(map(float, x)) for x in p]
    q = [tuple(map(float, x)) for x in q]
    if _signed(p) < 0:
        p = p[::-1]
    if _signed(q) < 0:
        q = q[::-1]
    inter = _clip(p, q)
    ia = abs(_signed(inter)) if len(inter) >= 3 else 0.0
    u = abs(_signed(p)) + abs(_signed(q)) - ia
    return ia / u if u > 0 else 0.0
