# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行（只用 CPU）。
# v12 的 68 個裂縫，依三個偵測器的一致程度分組：B＝baseline 標記、d＝新偵測器 1280（每框只留最高分類別 ≥0.25）、
# D＝新偵測器 1600（每類各自保留 ≥0.25）；另附 CNN 裂縫機率、1600 分數、航段。也列出還沒判、但有兩個以上偵測器同意的候選。
# 已知：11/10 加入的「只有 d」22 個整體很準；11/11 拿掉的 10 個（三者都不認或只有 CNN）大多是誤報。
# 只用測試影像推論與我們自己的預測，不讀任何標註。
import collections, json, os, pathlib, sys

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
det_eo = load(ROOT/'runs/submit/v5c/det_eo_base.json')['pred']
J = load(ROOT/'runs/research_20261110/joint_mc3_test_scores.json')['scores']['argmax']
V = load(ROOT/'runs/research_20261110/joint_mc3_variants.json')['scores']['EO_1600']['IoU>=0.5']
v5c = load(ROOT/'runs/submit/v5c/submission.json')
base = {(k, int(r['obj'])) for k, rows in load(ROOT/'runs/submit/v5c/pdet_eo_base.json').items() if k in det_eo for r in rows if r['p_det'] == 1.0}
cls_eo = load(ROOT/'runs/submit/v5c/cls_eo.json')
cnn = {k: {r['obj']: r['p_cls'][2] for r in cls_eo[k]} for k in det_eo}
seg_of = {}
for sg in load(ROOT/'runs/explore/test_segments.json'):
    for fr in sg['frames']:
        seg_of[fr] = str(sg['seg']) if sg['seg'] < 8 else 'other'
existing = {(k, i) for k in det_eo for i, o in enumerate(v5c[k]) if o['label'] == 'crack'}
A = {(k, i) for k in det_eo for i, v in enumerate(J[k]) if v >= 0.25} - existing
removed10 = {(k, i) for k, i in existing if J[k][i] < 0.25 and V[k][i] < 0.25}
v12 = (existing | A) - removed10
if len(v12) != 68:
    raise SystemExit(f'v12 crack set has {len(v12)}')


def tier(k, i):
    return ''.join(c for c, on in (('B', (k, i) in base), ('d', J[k][i] >= 0.25), ('D', V[k][i] >= 0.25)) if on) or '-'


groups = collections.defaultdict(list)
for k, i in v12:
    groups[tier(k, i)].append((k, i))
out = {'v12_cracks': len(v12), 'tiers': {}}
for t, members in sorted(groups.items(), key=lambda kv: -len(kv[1])):
    out['tiers'][t] = {'n': len(members), 'segments': dict(collections.Counter(seg_of.get(pathlib.Path(k).stem, '?') for k, _ in members)),
                       'v1600_min_median': [round(min(V[k][i] for k, i in members), 3), round(sorted(V[k][i] for k, i in members)[len(members) // 2], 3)],
                       'cnn_ge_0.5': sum(cnn[k].get(i, 0) >= 0.5 for k, i in members),
                       'members': sorted(f'{pathlib.Path(k).stem}:{i}' for k, i in members) if len(members) <= 15 else None}
cand = [(k, i) for k in det_eo for i in range(len(det_eo[k])) if (k, i) not in v12 and len(tier(k, i).replace('-', '')) >= 2]
out['not_flagged_but_two_detectors_agree'] = {'n': len(cand), 'tiers': dict(collections.Counter(tier(k, i) for k, i in cand)),
                                              'members': sorted(f'{pathlib.Path(k).stem}:{i}' for k, i in cand)[:30]}
print(json.dumps(out, ensure_ascii=False, indent=1))
