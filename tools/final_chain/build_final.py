# 最終檔候選（11/23）：v17_geoEO ＋ 已量過的小項。純 Python，只用自己的提交檔與清單；不看測試影像、不用標註。
#   改標籤（熱點→正常，拿掉成因）：灰階同型 7 個（v20_positions['gray7']）、19 個被加回的 VLM-128 成員（現行熱點 ∩ v10 VLM 否決 128 ∩ v19 VLM 說否 80）、
#     另可加 --extra <清單 JSON>（{'relabeled': [[影格名, 物件編號], ...]}，例如 v23c 保留後）。
#   刪框（最後才刪，避免編號位移）：IR 碎框（面積 <0.5×同影像預測中位、且 ≥30% 落在另一個較大預測內；應為 45 個，和 v20 相同）、
#     同影像兩個正常框 IoU ≥0.9 的重複框（刪編號較大的那個）。
# 核對：底版 MD5；碎框清單和 v20 相同；改標籤的都是熱點；新檔每個物件都能在底版同影像同框找到；（標籤、成因）組合全檔不能被拿光。
import argparse, collections, hashlib, json, pathlib
ap = argparse.ArgumentParser(); ap.add_argument('--extra', default=''); ap.add_argument('--out', default=''); a = ap.parse_args()
T = pathlib.Path(__import__('os').environ['AICUP_WORK']); up = pathlib.Path(__import__('os').environ.get('AICUP_UPLOAD') or pathlib.Path.home() / 'Downloads/aicup_upload')
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))  # noqa: E731
b = (up/'v17_geoEO/submission.json').read_bytes(); assert hashlib.md5(b).hexdigest() == '993a193efdaebf443183b94a7eef814a'
base = json.loads(b.decode('utf-8')); keyof = {stem(k): k for k in base}


def area(P):
    return 0.5 * sum(P[i][0] * P[(i + 1) % len(P)][1] - P[(i + 1) % len(P)][0] * P[i][1] for i in range(len(P)))


def ccw(P):
    P = [tuple(map(float, q)) for q in P]
    return P if area(P) >= 0 else P[::-1]


def clip(S, C):
    out = S
    for i in range(len(C)):
        a1, a2 = C[i], C[(i + 1) % len(C)]
        inp, out = out, []
        if not inp:
            break
        side = lambda p: (a2[0] - a1[0]) * (p[1] - a1[1]) - (a2[1] - a1[1]) * (p[0] - a1[0])  # noqa: E731
        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]
            sp, sq = side(p), side(q)
            if sq >= 0:
                if sp < 0:
                    t = sp / (sp - sq); out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
                out.append(q)
            elif sp >= 0:
                t = sp / (sp - sq); out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def fragments(sub, modality):
    pos = []
    for k, objs in sub.items():
        if f'/{modality}/' not in k or not objs:
            continue
        P = [ccw(o['points']) for o in objs]; A = [abs(area(p)) for p in P]
        s = sorted(A); med = s[len(s) // 2] if len(s) % 2 else 0.5 * (s[len(s) // 2 - 1] + s[len(s) // 2])
        for i in range(len(P)):
            if med <= 0 or A[i] / med >= 0.5:
                continue
            ioa = max((abs(area(clip(P[i], P[j]))) / max(A[i], 1e-6) for j in range(len(P)) if j != i and A[j] > A[i]), default=0.0)
            if ioa >= 0.3:
                pos.append((k, i))
    return pos


def duplicates(sub):
    pos = []
    for k, objs in sub.items():
        P = [ccw(o['points']) for o in objs]; A = [abs(area(p)) for p in P]
        for i in range(len(P)):
            for j in range(i + 1, len(P)):
                if objs[i]['label'] != 'solar_panel' or objs[j]['label'] != 'solar_panel':
                    continue
                inter = abs(area(clip(P[i], P[j]))) if len(P[i]) >= 3 and len(P[j]) >= 3 else 0.0
                u = A[i] + A[j] - inter
                if u > 0 and inter / u >= 0.9:
                    pos.append((k, j))
    return sorted(set(pos))


v20 = load(T/'v20/v20_positions.json')
gray7 = {(k, int(i)) for k, i in v20['gray7']}
bags = {x['name']: x for x in load(T/'v20/bags.json')}
vg = {(stem(k), int(i)) for k, i in bags['v10_vlm_gate_cnn_crackC']['remove']}
vno = {(stem(k), int(i)) for k, i in bags['v19_vlmno80']['remove']}
cur_hot = {(stem(k), i) for k, objs in base.items() if '/IR/' in k for i, o in enumerate(objs) if o['label'] == 'hotspot'}
vlm19 = {(keyof[f], i) for f, i in (vg & vno & cur_hot)}
extra = set()
if a.extra:
    extra = {(keyof[f], int(i)) for f, i in load(a.extra)['relabeled']}
rel = gray7 | vlm19 | extra
for k, i in rel:
    assert base[k][i]['label'] == 'hotspot', (k, i)
frag = set(fragments(base, 'IR'))
assert frag == {(k, int(i)) for k, i in v20['ir_fragments']}, '碎框清單和 v20 不同'
dup = set(duplicates(base)) - frag
drop = frag | dup
assert not (rel & drop), '改標籤和刪框重疊'
new = {}
for k, objs in base.items():
    out = []
    for i, o in enumerate(objs):
        if (k, i) in drop:
            continue
        out.append({'label': 'solar_panel', 'points': o['points']} if (k, i) in rel else o)
    new[k] = out
# 核對：物件數、每個保留物件同框
for k, objs in base.items():
    kept = [i for i in range(len(objs)) if (k, i) not in drop]
    assert len(new[k]) == len(kept), k
    for o2, i in zip(new[k], kept):
        assert o2['points'] == objs[i]['points']
        assert o2 == ({'label': 'solar_panel', 'points': objs[i]['points']} if (k, i) in rel else objs[i])
cb = collections.Counter((o['label'], o.get('reason', '')) for v in base.values() for o in v if o['label'] != 'solar_panel')
cn = collections.Counter((o['label'], o.get('reason', '')) for v in new.values() for o in v if o['label'] != 'solar_panel')
lost = [c for c in cb if cn[c] == 0]
assert not lost, lost
data = json.dumps(new, ensure_ascii=False).encode('utf-8')
lab = lambda s: collections.Counter(o['label'] for v in s.values() for o in v)  # noqa: E731
print(f'改標籤：灰階 7 個 {len(gray7)}、VLM-128 成員 {len(vlm19)}、額外 {len(extra)}｜刪框：IR 碎框 {len(frag)}（各類別 {dict(collections.Counter(base[k][i]["label"] for k, i in frag))}）、'
      f'重複正常框 {len(dup)}（影像 {sorted({stem(k) for k, _ in dup})[:10]}）')
print(f'類別數 底版 {dict(lab(base))} → 新檔 {dict(lab(new))}｜拿光的組合 無｜MD5 {hashlib.md5(data).hexdigest()}')
if a.out:
    p = pathlib.Path(a.out); p.parent.mkdir(parents=True, exist_ok=True)
    assert not p.exists(), f'refusing to overwrite {p}'
    p.write_bytes(data)
