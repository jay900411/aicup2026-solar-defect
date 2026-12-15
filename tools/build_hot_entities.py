"""訓練集熱點觀測 → 實體模組編號（給 train_cls.py --entity-json 用；在 5090 上執行）。

用法：python -B -X utf8 tools/build_hot_entities.py --code <src 目錄> --reshoot <train_ir_reshoot.json> --train-root <訓練資料夾> --out <輸出 JSON> [--r-min 0.8]
- 來源：11/14 訓練集 IR 重拍配對（模組內部 5×9 圖樣、GT 框）。pairs 每筆有 k1、k2（影格）、r（相關）、i1、i2（逐模組對應的 GT 物件編號）。
- 做法：r≥r-min 的配對，把 (k1,i1[j]) 和 (k2,i2[j]) 併成同一實體（union-find）；只輸出 GT 標成 hotspot 的觀測，沒配到的熱點自成一個實體。
- 檢查：配對兩端標籤一致率（11/14 量到條件一致率 0.996，用來確認物件編號對齊）；熱點實體數（11/14 量到約 15 片）。
- 安全：--out 已存在就拒絕。
"""
import argparse
import collections
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code', required=True); ap.add_argument('--reshoot', required=True); ap.add_argument('--train-root', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--r-min', type=float, default=0.8)
    ap.add_argument('--manifest', default='', help='切片清單 manifest_IR.csv：給了就輸出「影格|清單 obj」為鍵（靠質心對回 GT 模組；crops_rect 每個模組有兩列，obj 編號不等於 GT 編號）')
    ap.add_argument('--max-dist', type=float, default=8.0, help='清單列質心對 GT 模組質心的最大距離（像素）')
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f'{a.out} 已存在，拒絕覆寫')
    sys.path.insert(0, a.code)
    from spkit.data.labelme import load_train_gt, frame_ids
    frames = frame_ids(a.train_root, 'IR')
    gt = load_train_gt(a.train_root, frames=frames, modalities=('IR',))
    lab = {}
    for fr in frames:
        for j, o in enumerate(gt.get(f'train/IR/image/{fr}.jpg') or []):
            lab[(fr, j)] = o['label']
    with open(a.reshoot, encoding='utf-8') as f:
        pairs = json.load(f)['pairs']
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    agree = collections.Counter(); used = 0
    for p in pairs:
        if p.get('r') is None or p['r'] < a.r_min:
            continue
        used += 1
        for i1, i2 in zip(p['i1'], p['i2']):
            u, v = (p['k1'], int(i1)), (p['k2'], int(i2))
            if u not in lab or v not in lab:
                agree['missing'] += 1; continue
            hu, hv = lab[u] == 'hotspot', lab[v] == 'hotspot'
            if hu or hv:
                agree['hot_same' if hu == hv else 'hot_diff'] += 1
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
    hot = sorted(k for k, v in lab.items() if v == 'hotspot')
    root_id = {}
    out = {}
    for k in hot:
        r = find(k)
        root_id.setdefault(r, f'e{len(root_id)}')
        out[f'{k[0]}|{k[1]}'] = root_id[r]
    sizes = collections.Counter(out.values())
    mstat = {}
    if a.manifest:
        import csv
        from spkit.entity_weights import match_by_centroid
        cen = lambda pts: (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
        gt_xy = {fr: [cen(o['points']) for o in (gt.get(f'train/IR/image/{fr}.jpg') or [])] for fr in frames}
        by_frame = collections.defaultdict(list)
        with open(a.manifest, encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if r['frame'] in gt_xy:
                    by_frame[r['frame']].append(r)
        mout, agree_lab, unmatched, hot_rows = {}, collections.Counter(), 0, 0
        for fr, rows in by_frame.items():
            xy = [cen([tuple(float(v) for v in p.split(',')) for p in r['quad'].split(';')]) for r in rows]
            js = match_by_centroid(xy, gt_xy[fr], a.max_dist)
            for r, j in zip(rows, js):
                hot_rows += r['label'] == 'hotspot'
                if j is None:
                    unmatched += 1; continue
                agree_lab['same' if (lab[(fr, j)] == 'hotspot') == (r['label'] == 'hotspot') else 'diff'] += 1
                k = f'{fr}|{j}'
                if k in out and r['label'] == 'hotspot':
                    mout[f"{fr}|{r['obj']}"] = out[k]
        mstat = {'manifest_rows_train': sum(len(v) for v in by_frame.values()), 'manifest_hot_rows': hot_rows, 'unmatched_rows': unmatched,
                 'label_agreement': dict(agree_lab), 'mapped_hot_rows': len(mout), 'mapped_entities': len(set(mout.values()))}
        out = mout
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False)
    if mstat:
        print(json.dumps({'manifest': mstat}, ensure_ascii=False))
    print(json.dumps({'pairs_used': used, 'hot_obs': len(hot), 'hot_entities': len(sizes), 'top_sizes': sorted(sizes.values(), reverse=True)[:12],
                      'singletons': sum(1 for v in sizes.values() if v == 1), 'pair_label_agreement': dict(agree),
                      'hot_agree_rate': round(agree['hot_same'] / max(agree['hot_same'] + agree['hot_diff'], 1), 4)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
