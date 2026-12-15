# 組檔共用檢查（11/25 加）：舊的「文字斷崖保護」只看我們自己的（標籤、成因句）組合，鍵錯了，
# 官方是依真值類別、按位置配對，而訓練集的成因類別跟著航次走。這裡改看「航段型態（最近訓練航次）× 異常標籤」與「大航段（≥10 張）× 異常標籤」：
# 改動前有預測、改動後變 0 的，除非列在 allow 裡，一律擋下。另附純 Python 凸多邊形 IoU。
import collections, json, pathlib
REPO = pathlib.Path(__import__('os').environ.get('AICUP_REPO', '.') + '')
_segs = json.loads((REPO / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
SEG_OF, TYPE_OF, NFR = {}, {}, {}
for _s in _segs:
    _fr = _s['frames'] if isinstance(_s['frames'], list) else json.loads(_s['frames'].replace("'", '"'))
    for _x in _fr:
        SEG_OF[str(_x)] = _s['seg']
    TYPE_OF[_s['seg']] = _s['nn_votes'][0][0] if _s.get('nn_votes') else '?'
    NFR[_s['seg']] = len(_fr)


def _keys(sub):
    c = collections.Counter()
    for k, objs in sub.items():
        sg = SEG_OF.get(pathlib.Path(k).stem)
        mod = 'IR' if '/IR/' in k else 'EO'
        for o in objs:
            if o.get('label') in ('hotspot', 'crack'):
                c[('type', TYPE_OF.get(sg, '?'), mod, o['label'])] += 1
                if sg is not None and NFR.get(sg, 0) >= 10:
                    c[('seg', sg, mod, o['label'])] += 1
    return c


def check(before, after, allow=()):
    """回傳 (lost, table)：lost＝改動前 >0、改動後 0、且不在 allow 的鍵。"""
    b, a = _keys(before), _keys(after)
    lost = [k for k in b if b[k] > 0 and a.get(k, 0) == 0 and k not in set(allow)]
    table = {f'{k[0]}:{k[1]}:{k[2]}:{k[3]}': (b.get(k, 0), a.get(k, 0)) for k in sorted(set(b) | set(a), key=str) if b.get(k, 0) != a.get(k, 0)}
    return lost, table


def _area(p):
    return 0.5 * abs(sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p))))


def _ccw(p):
    s = sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p)))
    return p if s > 0 else p[::-1]


def _clip(subj, clip):
    out = subj
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        inp, out = out, []
        if not inp:
            break
        side = lambda q: (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0])  # noqa: E731
        for j in range(len(inp)):
            cur, prev = inp[j], inp[j - 1]
            sc, sp = side(cur), side(prev)
            if sc >= 0:
                if sp < 0:
                    t = sp / (sp - sc); out.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
                out.append(cur)
            elif sp >= 0:
                t = sp / (sp - sc); out.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
    return out


def iou(p, q):
    p = _ccw([tuple(map(float, x)) for x in p]); q = _ccw([tuple(map(float, x)) for x in q])
    inter = _clip(p, q)
    ia = _area(inter) if len(inter) >= 3 else 0.0
    u = _area(p) + _area(q) - ia
    return ia / u if u > 0 else 0.0
