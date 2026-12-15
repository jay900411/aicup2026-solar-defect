# 經 stdin 送到 5090（只讀）：11/29 晚查有裂縫的板子會不會因為裂縫出現長條熱點、會不會被標註——先用訓練集官方標註看影格層級的關係：
#   ① 可見光（EO）和紅外（IR）的影格檔名是否成對；② 標了裂縫的 EO 影格，對應 IR 影格有沒有熱點標註、熱點長寬比；
#   ③ 和沒有裂縫的成對影格比（熱點出現率、長寬比分布）。模組層級的對應（哪片裂縫板對到哪片 IR 板）要對位，這裡先不做。
import json, pathlib, sys, collections
import numpy as np, cv2
ROOT = pathlib.Path(sys.executable).parents[2]
sys.path.insert(0, str(ROOT / 'code_releases' / 'hardneg-fb291de' / 'src'))
from spkit.data.labelme import load_train_gt  # noqa: E402
tr = ROOT / 'data/train/9_16_train_set/train'
gi = load_train_gt(str(tr), modalities=('IR',)); ge = load_train_gt(str(tr), modalities=('EO',))
stem = lambda k: pathlib.Path(k).stem  # noqa: E731
si = {stem(k): k for k in gi}; se = {stem(k): k for k in ge}
both = sorted(set(si) & set(se))


def ar(o):
    pts = np.asarray(o['points'], np.float32).reshape(-1, 2)
    (cx, cy), (w, h), a = cv2.minAreaRect(pts)
    return max(w, h) / max(min(w, h), 1e-3), w * h


labs_e = collections.Counter(o['label'] for k in ge for o in ge[k]); labs_i = collections.Counter(o['label'] for k in gi for o in gi[k])
crack_frames = [s for s in both if any(o['label'] == 'crack' for o in ge[se[s]])]
nocrack = [s for s in both if s not in set(crack_frames)]
def hot(s):
    return [o for o in gi[si[s]] if o['label'] == 'hotspot']
def summ(frames):
    hs = [ar(o) for s in frames for o in hot(s)]
    return {'frames': len(frames), 'frames_with_hotspot': sum(1 for s in frames if hot(s)), 'hotspots': len(hs),
            'aspect_q25_50_75': [round(float(np.percentile([a for a, _ in hs], q)), 2) for q in (25, 50, 75)] if hs else None,
            'aspect_ge3_frac': round(float(np.mean([a >= 3 for a, _ in hs])), 3) if hs else None}
out = {'ir_frames': len(gi), 'eo_frames': len(ge), 'paired_by_stem': len(both), 'labels_eo': dict(labs_e), 'labels_ir': dict(labs_i),
       'example_keys': [list(gi)[:2], list(ge)[:2]], 'obj_keys': sorted(gi[next(iter(gi))][0].keys()) if gi else None,
       'crack_frames': summ(crack_frames), 'no_crack_frames': summ(nocrack),
       'crack_per_frame_q': [int(np.percentile([sum(o['label'] == 'crack' for o in ge[se[s]]) for s in crack_frames], q)) for q in (50, 90)] if crack_frames else None,
       'reasons_hot_in_crack_frames': collections.Counter(str(o.get('reason')) for s in crack_frames for o in hot(s)).most_common(15),
       'reasons_hot_other': collections.Counter(str(o.get('reason')) for s in nocrack for o in hot(s)).most_common(15),
       'reasons_crack': collections.Counter(str(o.get('reason')) for k in ge for o in ge[k] if o['label'] == 'crack').most_common(15),
       'crack_frame_stems': crack_frames[:400]}
print(json.dumps(out, ensure_ascii=False))
