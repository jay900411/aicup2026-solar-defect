#!/usr/bin/env python3
"""根因句、跨模態共現、拍攝群組分布。用法: python -I -X utf8 tools/explore_reasons.py --train <.../train> --groups <train_groups.csv>"""
import argparse, json, os, collections, csv

def load(p):
    with open(p, encoding='utf-8') as f: return json.load(f)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--train', required=True); ap.add_argument('--groups', required=True)
    a = ap.parse_args()
    eo_dir = os.path.join(a.train, 'EO', 'label'); ir_dir = os.path.join(a.train, 'IR', 'label')
    frames = sorted(os.path.splitext(f)[0] for f in os.listdir(eo_dir) if f.endswith('.json'))
    grp = {}
    with open(a.groups, encoding='utf-8-sig') as f:
        for r in csv.DictReader(f): grp[r['frame_id'].strip()] = r['group'].strip()
    print(f'[frames] {len(frames)} ; groups csv rows={len(grp)} ; frames without group={sum(1 for x in frames if x not in grp)}')
    reasons = {'crack': collections.Counter(), 'hotspot': collections.Counter()}
    per_frame = {}
    G = collections.defaultdict(lambda: {'frames': 0, 'eo_panels': 0, 'ir_panels': 0, 'crack': 0, 'hotspot': 0, 'crack_imgs': 0, 'hotspot_imgs': 0, 'crack_reasons': set(), 'hotspot_reasons': set()})
    for fr in frames:
        eo = load(os.path.join(eo_dir, fr + '.json')); ir = load(os.path.join(ir_dir, fr + '.json'))
        g = grp.get(fr, '?'); S = G[g]; S['frames'] += 1
        nc = nh = 0
        for s in eo.get('shapes', []):
            if s['label'] == 'crack': nc += 1; reasons['crack'][(s.get('reason') or '').strip()] += 1; S['crack_reasons'].add((s.get('reason') or '').strip())
            else: S['eo_panels'] += 1
        for s in ir.get('shapes', []):
            if s['label'] == 'hotspot': nh += 1; reasons['hotspot'][(s.get('reason') or '').strip()] += 1; S['hotspot_reasons'].add((s.get('reason') or '').strip())
            else: S['ir_panels'] += 1
        S['crack'] += nc; S['hotspot'] += nh; S['crack_imgs'] += nc > 0; S['hotspot_imgs'] += nh > 0
        per_frame[fr] = (nc, nh, g)
    print('\n===== per-group =====')
    print(f'{"group":6s} {"frames":>6s} {"eo_pan":>7s} {"ir_pan":>7s} {"crack":>6s} {"crk_img":>7s} {"hotspot":>8s} {"hot_img":>7s} {"#crk_rsn":>8s} {"#hot_rsn":>8s}')
    for g in sorted(G):
        S = G[g]; print(f'{g:6s} {S["frames"]:6d} {S["eo_panels"]:7d} {S["ir_panels"]:7d} {S["crack"]:6d} {S["crack_imgs"]:7d} {S["hotspot"]:8d} {S["hotspot_imgs"]:7d} {len(S["crack_reasons"]):8d} {len(S["hotspot_reasons"]):8d}')
    co = collections.Counter((nc > 0, nh > 0) for nc, nh, _ in per_frame.values())
    print('\n===== co-occurrence per frame (has_crack_in_EO, has_hotspot_in_IR) =====')
    for k, v in sorted(co.items()): print(f'  crack={k[0]!s:5s} hotspot={k[1]!s:5s} : {v}')
    both = [(fr, nc, nh) for fr, (nc, nh, g) in per_frame.items() if nc > 0 and nh > 0]
    print('  frames with both:', len(both), '; count equality nc==nh in', sum(1 for _, nc, nh in both if nc == nh), 'of', len(both))
    print('  distribution of crack count per image:', sorted(collections.Counter(nc for nc, _, _ in per_frame.values() if nc).items()))
    print('  distribution of hotspot count per image:', sorted(collections.Counter(nh for _, nh, _ in per_frame.values() if nh).items()))
    for cls in ('crack', 'hotspot'):
        print(f'\n===== unique {cls} reasons: {len(reasons[cls])} (total {sum(reasons[cls].values())}) =====')
        for i, (s, n) in enumerate(reasons[cls].most_common(), 1): print(f'{i:3d} x{n:3d}  {s}')

if __name__ == '__main__':
    main()
