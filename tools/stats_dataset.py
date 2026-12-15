#!/usr/bin/env python3
"""探索性資料統計：在 5090 上跑。對任意目錄下的標註 JSON 做格式偵測與統計。
用法: python3 -I stats_dataset.py --root <DATA/train> [--out summary.json] [--max-iou 20000]
輸出：JSON 結構樣本、每模態類別數、影像尺寸、每圖物件數、多邊形點數、文字欄位唯一句數、多邊形 vs 外接矩形 IoU 分布。
"""
import argparse, json, os, sys, collections, random, statistics

def find_jsons(root):
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if fn.lower().endswith('.json'):
                yield os.path.join(dp, fn)

def modality_of(path):
    p = path.upper().replace('\\', '/')
    for tag in ('/IR/', '_IR', 'THERMAL'):
        if tag in p: return 'IR'
    for tag in ('/RGB/', '/EO/', '_RGB', '_EO', 'VISIBLE'):
        if tag in p: return 'RGB'
    return 'UNKNOWN'

def walk_strings(obj, prefix=''):
    """yield (keypath, string) for every string leaf."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk_strings(v, f'{prefix}.{k}' if prefix else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:50]):
            yield from walk_strings(v, f'{prefix}[]')
    elif isinstance(obj, str):
        yield prefix, obj

def poly_area(pts):
    n = len(pts); a = 0.0
    for i in range(n):
        x1, y1 = pts[i]; x2, y2 = pts[(i + 1) % n]
        a += x1 * y2 - x2 * y1
    return abs(a) / 2.0

def iou_poly_vs_rects(pts, scale=1.0):
    """回傳 (IoU vs 軸對齊外接矩形, IoU vs 最小面積旋轉矩形或 None)。用 cv2 遮罩計算。"""
    try:
        import numpy as np, cv2
    except Exception:
        # 無 cv2：只算軸對齊，用面積近似（多邊形面積 / bbox 面積；多邊形完全在 bbox 內故 IoU = area_poly/area_bbox）
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        bb = (max(xs) - min(xs)) * (max(ys) - min(ys))
        return (poly_area(pts) / bb if bb > 0 else None), None
    P = np.array(pts, dtype=np.float32) * scale
    x0, y0 = P.min(0); x1, y1 = P.max(0)
    w = int(x1 - x0) + 3; h = int(y1 - y0) + 3
    if w <= 0 or h <= 0: return None, None
    Q = (P - [x0 - 1, y0 - 1]).astype(np.int32)
    m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [Q], 1)
    ap = poly_area([tuple(q) for q in Q.tolist()]) 
    bb_area = float(w - 2) * float(h - 2)
    iou_aabb = (m.sum() / bb_area) if bb_area > 0 else None   # poly ⊂ aabb
    rect = cv2.minAreaRect(Q.astype(np.float32)); box = cv2.boxPoints(rect).astype(np.int32)
    mr = np.zeros((h, w), np.uint8); cv2.fillPoly(mr, [box], 1)
    inter = np.logical_and(m, mr).sum(); union = np.logical_or(m, mr).sum()
    return iou_aabb, (inter / union if union > 0 else None)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', required=True); ap.add_argument('--out', default=None)
    ap.add_argument('--max-iou', type=int, default=20000, help='最多抽多少個多邊形算 IoU'); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); random.seed(a.seed)
    files = list(find_jsons(a.root)); print(f'[files] {len(files)} json under {a.root}')
    if not files: sys.exit(1)
    # 1) 結構樣本
    sample = files[0]
    with open(sample, encoding='utf-8') as f: j = json.load(f)
    def skeleton(o, depth=0):
        if depth > 3: return '...'
        if isinstance(o, dict): return {k: skeleton(v, depth + 1) for k, v in list(o.items())[:30]}
        if isinstance(o, list): return [skeleton(o[0], depth + 1)] if o else []
        return type(o).__name__
    print('[sample]', sample); print(json.dumps(skeleton(j), ensure_ascii=False, indent=1)[:3000])
    # 2) 逐檔統計
    per_mod = collections.defaultdict(lambda: {'images': 0, 'labels': collections.Counter(), 'shape_types': collections.Counter(),
                                                'objs_per_img': [], 'pts_per_poly': collections.Counter(), 'sizes': collections.Counter(),
                                                'text_fields': collections.defaultdict(collections.Counter), 'scene_ids': set(), 'bad': 0})
    polys = []  # (modality, label, pts)
    for fp in files:
        mod = modality_of(fp); S = per_mod[mod]
        try:
            with open(fp, encoding='utf-8') as f: j = json.load(f)
        except Exception:
            S['bad'] += 1; continue
        S['images'] += 1
        H = j.get('imageHeight') or j.get('height') or (j.get('image') or {}).get('height'); W = j.get('imageWidth') or j.get('width') or (j.get('image') or {}).get('width')
        S['sizes'][f'{W}x{H}'] += 1
        for k in ('scene_id', 'sceneId', 'scene'):
            if k in j: S['scene_ids'].add(str(j[k]))
        shapes = j.get('shapes') or j.get('regions') or j.get('annotations') or []
        S['objs_per_img'].append(len(shapes))
        for s in shapes:
            if not isinstance(s, dict): continue
            lab = s.get('label') or s.get('class') or s.get('category') or '?'
            S['labels'][str(lab)] += 1; S['shape_types'][str(s.get('shape_type', 'n/a'))] += 1
            pts = s.get('points') or s.get('polygon') or []
            if pts and isinstance(pts[0], (list, tuple)):
                S['pts_per_poly'][len(pts)] += 1; polys.append((mod, str(lab), [tuple(map(float, p)) for p in pts]))
            for kp, sv in walk_strings(s):
                if kp.split('.')[-1] in ('label', 'shape_type', 'group_id', 'imagePath') or not sv.strip(): continue
                if len(sv) >= 4 and not sv.replace('.', '').replace('-', '').isdigit(): S['text_fields'][kp][sv] += 1
        for kp, sv in walk_strings({k: v for k, v in j.items() if k not in ('shapes', 'regions', 'annotations', 'imageData')}):
            if kp in ('imagePath', 'version') or len(sv) < 6: continue
            if any(t in kp.lower() for t in ('reason', 'cause', 'desc', 'text', 'caption', 'root')): S['text_fields'][kp][sv] += 1
    # 3) 列印
    for mod, S in per_mod.items():
        print(f'\n===== modality {mod}: images={S["images"]} bad={S["bad"]} scenes={len(S["scene_ids"])}')
        print(' labels:', dict(S['labels'].most_common())); print(' shape types:', dict(S['shape_types']))
        o = S['objs_per_img']; print(f' objs/img: mean={statistics.mean(o):.1f} median={statistics.median(o)} max={max(o)} zero={sum(1 for x in o if x == 0)}' if o else ' objs/img: n/a')
        print(' points/poly:', dict(sorted(S['pts_per_poly'].items())[:12])); print(' sizes (top):', S['sizes'].most_common(8))
        for kp, c in S['text_fields'].items():
            tot = sum(c.values()); print(f' text field {kp}: {tot} strings, {len(c)} unique'); 
            for sv, n in c.most_common(8): print(f'    {n:5d}  {sv[:100]}')
    # 4) 多邊形 vs 矩形 IoU
    if polys:
        random.shuffle(polys); sub = polys[:a.max_iou]; res = collections.defaultdict(lambda: {'aabb': [], 'minrect': []})
        for mod, lab, pts in sub:
            if len(pts) < 3: continue
            ia, im = iou_poly_vs_rects(pts)
            if ia is not None: res[(mod, lab)]['aabb'].append(ia)
            if im is not None: res[(mod, lab)]['minrect'].append(im)
        print('\n===== polygon vs rectangle IoU (sampled %d) =====' % len(sub))
        def q(v):
            if not v: return 'n/a'
            v = sorted(v); n = len(v); return f'n={n} mean={statistics.mean(v):.3f} p10={v[int(0.1*n)]:.3f} p50={v[n//2]:.3f} frac<0.5={sum(1 for x in v if x < 0.5)/n:.3f}'
        for (mod, lab), r in sorted(res.items()):
            print(f' {mod:8s} {lab:16s} vs axis-aligned bbox: {q(r["aabb"])}'); print(f' {mod:8s} {lab:16s} vs min-area rect  : {q(r["minrect"])}')
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            json.dump({m: {'images': S['images'], 'labels': dict(S['labels']), 'sizes': dict(S['sizes'].most_common(20)),
                           'text_unique': {k: len(c) for k, c in S['text_fields'].items()}} for m, S in per_mod.items()}, f, ensure_ascii=False, indent=1)
        print('[out]', a.out)

if __name__ == '__main__':
    main()
