# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行（只用 CPU）。
# 灰階 IR 的熱點候選池（從未量過）：灰階影像的模組中，三個訊號各自與兩兩同意的數量：
#   C＝CNN 熱點機率 ∈ [0.001, 0.05)（CNN≥0.05 的已在 v5c：其中 21 個留在 B、93 個 11/11 證實多為誤報已拿掉）；
#   R＝relhot ≥ 0.5；D＝合併偵測器（每類各自保留，1280）熱點分數 ≥ 0.05。
# 也統計每張影像的候選數與航段分布。只用測試影像推論與我們自己的預測，不讀任何標註。
import collections, json, os, pathlib, sys

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
det_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det = det_doc['pred']
colored = {k: v['colored'] for k, v in det_doc['raw'].items()}
cls = load(ROOT/'runs/submit/v5c/cls_ir.json'); rel_doc = load(ROOT/'runs/submit/v3/relhot_ir.json')
cnn = {k: {int(o['obj']): o['p_cls'][1] for o in v} for k, v in cls.items()}
rel = {k: {int(o['obj']): o['p_rel'] for o in v} for k, v in rel_doc.items()}
D = load(ROOT/'runs/research_20261110/joint_mc3_variants.json')['scores']['IR_A_gray1280']['IoU>=0.5']
seg_of = {}
for sg in load(ROOT/'runs/explore/test_segments.json'):
    for fr in sg['frames']:
        seg_of[fr] = str(sg['seg']) if sg['seg'] < 8 else 'other'
gray = [k for k in det if not colored[k]]
mods = [(k, i) for k in gray for i in range(len(det[k]))]
sig = {ki: (0.001 <= cnn[ki[0]][ki[1]] < 0.05, rel[ki[0]][ki[1]] >= 0.5, D[ki[0]][ki[1]] >= 0.05) for ki in mods}
high = {ki for ki in mods if cnn[ki[0]][ki[1]] >= 0.05}  # v5c 的灰階熱點（21 個在 B、93 個已拿掉）
cand = {ki: s for ki, s in sig.items() if ki not in high}
combo = collections.Counter(''.join(c for c, on in zip('CRD', s) if on) or '-' for s in cand.values())
two = {ki for ki, s in cand.items() if sum(s) >= 2}
out = {'gray_images': len(gray), 'gray_modules': len(mods), 'cnn_ge_0.05(v5c)': len(high),
       'single_signal_counts': {'C': sum(s[0] for s in cand.values()), 'R': sum(s[1] for s in cand.values()), 'D': sum(s[2] for s in cand.values())},
       'combos': dict(combo.most_common()), 'two_or_more': len(two),
       'two_or_more_by_segment': dict(collections.Counter(seg_of.get(pathlib.Path(k).stem, '?') for k, _ in two)),
       'two_or_more_images': len({k for k, _ in two}),
       'max_per_image': max(collections.Counter(k for k, _ in two).values()) if two else 0}
print(json.dumps(out, ensure_ascii=False, indent=1))
