"""5090 CPU：e3i 試跑裡踢掉「白天的暗弧」（12/04：官方真實暗弧只有 G07 一片、都不是白天亮板子，真實資料裡可能根本沒有白天的暗弧，所以踢掉這種合成資料）。
判定：VLM 實際會看到的那張——正例通過逐張檢查用 GAN 精修圖，沒通過用手繪原樣——板子平均亮度 ≥ 150 的暗弧，整對（正＋負）不用。白點、裂紋不動。
輸出 crack_gan/e3i_smoke/exclude_daytime_arcs.json（並印出內容）、cache/tmp/e3i_daytime_removed_kept.png（踢掉的 12 張｜留下的 12 張，都是貼回影格的樣子）。"""
import json, pathlib, sys
import numpy as np
R = pathlib.Path(sys.executable).resolve().parents[2]
pkg = R/'code_releases/aicup_solar_v23_8ed4c41'; tools = pkg/'code/tools'
sys.path[:0] = [str(R/'code_releases/vlmhn-5bd76ec/src'), str(R/'envs/vlm_adapter_libs_0171'), str(tools)]
import cv2
from PIL import Image, ImageDraw, ImageFont
import crack_synth_eo as cs
import crack_gan_eo_v2 as v2
from vlm_train_ir_aug import crop
TH = 150.0
A = R/'runs/synth_keep/aicup_synth'; O = A/'crack_gan/e3i_smoke'; sd = A/'crack_eo_v7'
man = json.loads((sd/'manifest.json').read_bytes()); rows = man['rows']
surv = json.loads((O/'survival_v2.json').read_bytes()); tfs = json.loads((O/'refined/transforms.json').read_bytes()); nbs = json.loads((O/'refined/neighbours.json').read_bytes())
nm = lambda x: pathlib.Path(x['patch']).name; rd = lambda p: cv2.imread(str(p), cv2.IMREAD_COLOR)
arcs = [x for x in rows if x['label'] == 'crack' and x['kind'] == 'arc']; info = []
for x in arcs:
    ok = surv[nm(x)]['pass']; img = rd(O/'refined'/nm(x)) if ok else rd(sd/x['patch']); m = img.max(-1) > 8
    info.append((int(x['pair']), ok, float(img[m].mean()) if m.any() else 0.0, x))
day = sorted({p for p, ok, b, _ in info if b >= TH})
out = {'rule': f'drop whole synthetic pairs whose dark-arc positive, as the VLM would see it (GAN-refined if it passed survival_v2, else hand-painted), has board mean brightness >= {TH:.0f}; spots and breaks untouched',
       'synth': 'runs/synth_keep/aicup_synth/crack_eo_v7', 'refined': 'runs/synth_keep/aicup_synth/crack_gan/e3i_smoke/refined', 'threshold': TH,
       'arc_pairs_total': len(arcs), 'dropped': len(day), 'dropped_refined': sum(1 for p, ok, b, _ in info if b >= TH and ok), 'dropped_handpainted_fallback': sum(1 for p, ok, b, _ in info if b >= TH and not ok), 'pairs': day}
(O/'exclude_daytime_arcs.json').write_text(json.dumps(out), encoding='utf-8'); print('EXCLUDE_JSON', json.dumps(out), flush=True)
br = np.array([b for _, _, b, _ in info]); print('arc board brightness q10/25/50/75/90:', np.percentile(br, [10, 25, 50, 75, 90]).round(1).tolist(), '| dropped', len(day), 'of', len(arcs), flush=True)
tr = R/'data/train/9_16_train_set/train'
def refined_of(x): return rd(O/'refined'/nm(x)) if (x['label'] != 'crack' or surv[nm(x)]['pass']) else None
def tf_of(x): return tfs[nm(x)] if (x['label'] != 'crack' or surv[nm(x)]['pass']) else None
def final_crop(x):
    im = cv2.imread(str(tr/'EO/image'/pathlib.Path(x['source']).name), cv2.IMREAD_COLOR); pr = [y for y in rows if y['pair'] == x['pair']]; w = rd(sd/x['window_png'])
    ex = [(np.asarray(e['quad'], np.float32), rd(O/'refined'/e['name']), tfs[e['name']]) for e in nbs.get(str(int(x['pair'])), [])] if surv[nm(x)]['pass'] else []
    if surv[nm(x)]['pass']: return crop(v2.final_frame(im, pr, lambda y: w, refined_of, tf_of, cs, np, cv2, extra=ex), np.asarray(x['quad'], np.float32))
    return crop(cs.compose_pair(im, pr, lambda y: w, None, np, cv2), np.asarray(x['quad'], np.float32))
FONT = 'C:/Windows/Fonts/msjh.ttc'; fh = ImageFont.truetype(FONT, 20); fs = ImageFont.truetype(FONT, 16); S = 230
def tile(img, t):
    im = Image.fromarray(cv2.resize(img, (S, S))[:, :, ::-1].copy()); d = ImageDraw.Draw(im); bb = d.textbbox((3, 2), t, font=fs); d.rectangle([0, 0, bb[2] + 3, bb[3] + 3], fill=(0, 0, 0)); d.text((3, 2), t, font=fs, fill=(255, 255, 0)); return np.array(im)[:, :, ::-1]
def bar(t, w):
    im = Image.new('RGB', (w, 36), (255, 255, 255)); ImageDraw.Draw(im).text((8, 6), t, font=fh, fill=(0, 0, 0)); return np.array(im)[:, :, ::-1]
rng = np.random.default_rng(3); rem = [t for t in info if t[2] >= TH]; keep = [t for t in info if t[2] < TH]
pr_ = sorted([rem[i] for i in rng.choice(len(rem), min(12, len(rem)), replace=False)], key=lambda t: -t[2]); pk_ = sorted([keep[i] for i in rng.choice(len(keep), min(12, len(keep)), replace=False)], key=lambda t: -t[2])
rowsimg = [bar(f'踢掉的白天暗弧（板子亮度 ≥ {TH:.0f}，共 {len(rem)} 對）隨機 12 張', 6*S)]
for j in range(0, len(pr_), 6): rowsimg.append(np.hstack([tile(final_crop(t[3]), f'踢掉｜亮度 {t[2]:.0f}') for t in pr_[j:j + 6]] + [np.zeros((S, S, 3), np.uint8)]*(6 - len(pr_[j:j + 6]))))
rowsimg.append(bar(f'留下的暗弧（板子亮度 < {TH:.0f}，共 {len(keep)} 對）隨機 12 張', 6*S))
for j in range(0, len(pk_), 6): rowsimg.append(np.hstack([tile(final_crop(t[3]), f'留下｜亮度 {t[2]:.0f}') for t in pk_[j:j + 6]] + [np.zeros((S, S, 3), np.uint8)]*(6 - len(pk_[j:j + 6]))))
cv2.imwrite(str(R/'cache/tmp/e3i_daytime_removed_kept.png'), np.vstack(rowsimg)); print('SHEET e3i_daytime_removed_kept.png', flush=True)
