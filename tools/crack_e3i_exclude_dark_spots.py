"""5090 CPU：裂縫合成要整對不用的清單＝白天暗弧 108 對（12/04 定門檻：板子平均亮度 ≥150 就踢掉）＋暗板上的合成白點（12/04 定為只踢暗板白點：官方白點裂縫 G01 全在白天亮板 209～232）。
亮度量法同白天暗弧：VLM 實際看到的那張（通過逐張檢查用精修、沒通過用手繪），板子平均亮度；白點 <150 整對不用。裂紋、暗弧（已踢白天的）不動。
輸出 crack_gan/e3i_smoke/exclude_daytime_arcs_dark_spots.json（並印出 JSON 給本機存一份）。"""
import json, pathlib, sys
from collections import Counter
import numpy as np
R = pathlib.Path(sys.executable).resolve().parents[2]
sys.path.insert(0, str(R/'envs/vlm_adapter_libs_0171'))
import cv2
TH = 150.0
A = R/'runs/synth_keep/aicup_synth'; O = A/'crack_gan/e3i_smoke'; sd = A/'crack_eo_v7'
rows = json.loads((sd/'manifest.json').read_bytes())['rows']; surv = json.loads((O/'survival_v2.json').read_bytes())
day = json.loads((O/'exclude_daytime_arcs.json').read_bytes()); dayp = set(int(p) for p in day['pairs']); assert len(dayp) == 108
nm = lambda x: pathlib.Path(x['patch']).name; rd = lambda p: cv2.imread(str(p), cv2.IMREAD_COLOR)
dark = []
for x in rows:
    if x['label'] != 'crack' or x['kind'] != 'spot': continue
    img = rd(O/'refined'/nm(x)) if surv[nm(x)]['pass'] else rd(sd/x['patch']); m = img.max(-1) > 8
    if (float(img[m].mean()) if m.any() else 0.) < TH: dark.append(int(x['pair']))
allp = sorted(dayp | set(dark)); assert not (dayp & set(dark))
kinds = Counter(x['kind'] for x in rows if x['label'] == 'crack' and int(x['pair']) not in set(allp))
out = {'rule': f'drop whole synthetic pairs: (a) the 108 daytime dark-arc pairs (board mean >= {TH:.0f}, set 12/04); (b) white-spot pairs whose positive, as the VLM sees it (GAN-refined if it passed survival_v2, else hand-painted), has board mean < {TH:.0f} (12/04: official white-spot cracks G01 are all on bright daytime boards)',
       'synth': 'runs/synth_keep/aicup_synth/crack_eo_v7', 'refined': 'runs/synth_keep/aicup_synth/crack_gan/e3i_smoke/refined', 'threshold': TH,
       'daytime_arc_pairs': len(dayp), 'dark_spot_pairs': len(dark), 'dropped': len(allp), 'kept_by_kind': dict(kinds), 'pairs': allp}
f = O/'exclude_daytime_arcs_dark_spots.json'; assert not f.exists(), 'exists; never overwrite'
f.write_text(json.dumps(out), encoding='utf-8'); print('SUMMARY', json.dumps({k: v for k, v in out.items() if k != 'pairs'}), flush=True); print('EXCLUDE_JSON', json.dumps(out), flush=True)
