"""測試 2 熱點：GAN 產生偽彩色合成圖，第二版。色盤固定（官方 Ironbow，可微分的線性內插），GAN 決定每個像素的灰階亮度。
h2（12/04 03:09 試跑，c1 不採用之後）：局部分支修「套過影格曲線的灰階」，標籤判別器的真實樣本是官方灰階線性、縮到段 0 大小。
h3（12/04 h2 試跑目視：熱點模組裡沒有方框狀亮塊、和正常分不出來，決定繼續修、放手讓 GAN 改）。改動都先量過：
- vlm2f_g1 本身就是「段 0 尺度＋段 0 式成像後的灰階」（vlm_synth_2f.py：frame_scale 61、render_he_pseudocolor、查表轉灰階之後才畫熱點）；
  h2 的標籤判別器拿官方線性灰階比，是比錯尺度。h3 的真實樣本改成「官方訓練集模組經 2f 同一套段 0 成像」，不含 G02（目視判斷不了的白色團狀光）。
- 局部分支改在 2f 尺度上先修（x'＝x＋局部修改），每張影格的單調曲線之後才套：標籤判別器看 x'（和官方真實樣本同尺度），
  偽彩色判別器看套曲線、上色後的樣子（真實＝測試段 0 偽彩色模組，不讀標註）。
- 熱點列的低頻限制放鬆（--lam-low-hot 0.25；正常列 --lam-low 2）：2f 合成把正負兩片都先調亮到影格第 99.5 百分位以上（vlm_synth_2f 第 50 行），
  套段 0 成像後整片在色盤頂端；要變成「有顏色的板子上一塊特白」，GAN 得能把板子整體壓回去。
- 保護：熱點列板內相關（x' 對 x）≥ --keep-corr-hot（0.7）＝熱點的位置與形狀不准改掉；正常列相關 ≥ --keep-corr-norm（0.8）且峰值 z 不高於輸入 --cap-norm（1.2）倍
  ＝不准畫出新亮點。峰值 z 只用在正常列：12/04 量過它抓得到小白點、抓不到大面積熱點，不當熱點目標。
- 逐張檢查：熱點列相關 ≥0.6；正常列相關 ≥0.6 且峰值比 ≤1.3，才用局部修改（不過的只套影格曲線）。
h4（12/04 h3 試跑：板子壓回橘紫色了、KID 8.85→6.34，但熱點一起不見——整片相關擋不住小面積被抹）：
- 熱點位置來自 tools/hot_masks_2f.py（原樣重做 2f 主迴圈，熱點成分圖層＝layer_for 真減假，拉正到同一套座標）：
  亮區 B＝圖層 > --mask-thr（方塊、尖點、光暈），暗框 Rg＝圖層 < −thr（2f 框住型的四周柔和暗框），其餘板內為 O。
- 熱點保護：B 不准變暗（平均掉不超過 0.03）；B 對 O 的對比不准比輸入小（2f 尺度），套曲線後也不低於輸入的 0.8 倍；暗框對 O 的對比不低於輸入的 0.7 倍。
  O 照樣可以壓回去（熱點列低頻限制維持 0.25）→「有顏色的板子上一塊特白」。
- 偽彩色判別器在熱點列碰到 B／Rg 的輸出格權重 --adv-in-hot（0）：它的真實樣本多半是正常模組，會推 GAN 抹熱點（同裂縫的做法）。
- 逐張檢查熱點列另加：B 對 O 的對比 ≥ 輸入 0.8 倍、套曲線後 ≥0.6 倍、B 平均掉不超過 0.06。
h5：熱點列除熱點區外和正常列同一個低頻限制 → 同對亮度差 +23 降到 +11，但熱點板仍整片黃白（2f 把八成的對先調亮到影格頂端，熱點白上加白看不出）。
h6：一次訓練同一對（--pair-tie）；兩列都可整體變暗（--lam-low-pair 0.25，熱點區不鎖），熱點列熱點區以外的平均變化要和同對正常列一樣（容許 0.02）
  → 兩片一起壓回段 0 的顏色、熱點區維持亮 → 有顏色的板子上一塊特白，且不會出現「板子亮＝熱點」的捷徑。
h7：h6 試跑同對亮度差 +2（捷徑沒了）、板子壓回橘色，但熱點只是淡黃（2f 畫的熱點約灰階 190）；熱點區套曲線後的平均至少到 --hot-white（0.82）
  ——段 0 每張等化，最熱處落在色盤頂端＝白；官方真熱點經段 0 成像也都是白色區。
h8：h7 試跑熱點變白了，但白色目標套在整個熱點區（含淡邊、光暈）→ 影格曲線整條上推，板子 174／167（段 0 154）、出現大片白暈；
  改成只要求核心（熱點層強度 ≥ 該列最大值一半）變白（--core-frac）；另量核心亮度、板子套曲線後亮度、扣掉熱點區後的同對差（分開「整片亮」捷徑與熱點本身）。
h9（12/04 h7 目視：框太明顯、太深，有些樣本嚴重變形，紫色板子突然變亮、方框又太暗，但也有做得不錯的）：
  暗框原本只有下限、判別器又在熱點附近遮掉 → 框被加深：加上限（2f 尺度與套曲線後都 ≤ 輸入 1.2 倍）；
  核心一律拉到純白 → 板子被調成紫色時從紫直接跳到白：核心目標改成 min(白, 板子＋0.6)、落差上限 0.8；逐張存活也擋這兩種；
  另量 官方真熱點（2f 段 0 成像）與最終合成的板內 p97−p50、暗框套曲線後的加深倍數、偏暗板子比例，同一把尺對照。
h10：h9 試跑量到暗框區平均比其餘板子亮（輸入中位 −8.9 灰階：暗框緊貼亮核心與光暈，只比緊鄰外圈暗），倍數上限對負數方向顛倒、494 張熱點被刷掉（通過 67%）；
  暗框深度改量「暗框對緊鄰外圈（外擴 2 px、扣掉亮區）」，輸入為正才管，上下限與逐張檢查都用這個（--frame-local）。
h11（12/04 h10 目視不可用：光暈保留，中心方框重做）：
  h8～h10 把 h7 的白色光暈誤當成問題拿掉（白色目標只套核心、再改成隨板子），但那個光暈正是做得好的部分。
  退回 h7：白色目標套整個熱點區（--core-frac 0 --core-target abs --core-jump-cap 0），只加 h7 目視指出的兩件：暗框上限（h10 的緊鄰外圈量法）、
  紫板子突然一塊白只在逐張檢查擋（--surv-jump-max 0.95，訓練不變）。
輸出（不覆寫）：runs/synth_keep/aicup_synth/hot_gan_colour/<cfg>/{G_ema.pt, refined/<row>.png（x'，2f 尺度灰階）, transforms.json（__meta__.order＋每張影格的 256 階曲線）,
  survival_hot.json, metrics.json（含 gate）, preview_real_vs_final.png（上排：官方真熱點經 2f 段 0 成像、測試段 0 隨機；下排：最終合成隨機）, diag_before_after.png, train.log, DONE}
"""
import argparse
import hashlib
import json
import math
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(sys.executable).resolve().parents[2]
A = ROOT/'runs/synth_keep/aicup_synth'
TEST = ROOT/'data/test/9_30_test_set'
HERE = pathlib.Path(__file__).resolve().parent
FONT = pathlib.Path('C:/Windows/Fonts/msjh.ttc')
LUT_JSON = ('data/derived/ironbow_lut.json', 'b79119c258cd07478c7a76df2bd3c63ae7f70141b7e0e8b93b0e96ed96ebc765')
PW, PH = 80, 128
QS = (1, 5, 10, 25, 50, 75, 90, 95, 99)
K = 16


def need(ok, msg):
    if not ok: raise SystemExit(msg)


def rect_gray(g, q, np, cv2):
    import hot_gan_colour as hgc
    _, m, _ = hgc.rect_transform(q, np, cv2)
    return cv2.warpPerspective(g, m, (PW, PH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def frame_q(g, np):
    nz = g[g > 8].astype(np.float32)
    return (np.percentile(nz, QS)/127.5 - 1.0).astype(np.float32) if nz.size else np.zeros(len(QS), np.float32)


def curve_table(inc, np):
    """16 段單調曲線（各段增量 inc，>0）→ 256 階查表（灰階 9..255 的對應；≤8 維持黑）。"""
    inc = np.asarray(inc, np.float64); knots = np.concatenate([[0.], np.cumsum(inc)])/inc.sum()*2 - 1
    xs = np.linspace(-1, 1, K + 1); g = np.arange(256, dtype=np.float64); x = g/127.5 - 1
    y = np.interp(x, xs, knots); out = np.round((y + 1)*127.5).clip(9, 255).astype(np.uint8); out[:9] = np.arange(9)
    return out


def _add_deltas(base_u8, out_f, rows, refined_dir, surv, np, cv2):
    """通過檢查的列：refined − 該列在 base_u8 上的拉正小塊，轉回影格座標疊到 out_f（板內內縮 1 px）。"""
    import hot_gan_colour as hgc
    for r in rows:
        name = f'{int(r["row"]):05d}.png'
        if not surv.get(name, {}).get('pass', False): continue
        ref = cv2.imread(str(pathlib.Path(refined_dir)/name), cv2.IMREAD_GRAYSCALE)
        if ref is None: raise FileNotFoundError(name)
        d = (ref.astype(np.int16) - rect_gray(base_u8, r['quad'], np, cv2).astype(np.int16)).astype(np.float32)
        o, _, inv = hgc.rect_transform(r['quad'], np, cv2)
        x0, y0 = np.floor(o.min(0)).astype(int) - 2; x1, y1 = np.ceil(o.max(0)).astype(int) + 3
        x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(base_u8.shape[1], x1), min(base_u8.shape[0], y1)
        t = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64) @ inv
        win = cv2.warpPerspective(d, t, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        m = np.zeros((y1 - y0, x1 - x0), np.uint8); cv2.fillPoly(m, [np.round(o - [x0, y0]).astype(np.int32)], 1); m = cv2.erode(m, np.ones((3, 3), np.uint8)).astype(bool)
        sub = out_f[y0:y1, x0:x1]; sub[m] += win[m]


def gan_frame_v2(gray, rows, refined_dir, tfs, surv, lut, np, cv2):
    """合成影格的最終樣子（官方色盤套色：q95、4:4:4、色度 1/4）。
    h3（transforms.json 的 __meta__.order＝local_then_curve）：灰階先疊局部修改（refined＝x' − 原灰階小塊）→ 整張套這張影格的曲線 → 上色。
    h2（沒有 __meta__）：整張先套曲線 → 疊局部修改（refined − 曲線後的小塊）→ 上色。"""
    order = tfs.get('__meta__', {}).get('order', 'curve_then_local')
    tab = np.asarray(tfs[rows[0]['frame']]['table'], np.uint8)
    if order == 'local_then_curve':
        out = gray.astype(np.float32); _add_deltas(gray, out, rows, refined_dir, surv, np, cv2)
        g_loc = np.where(gray <= 8, gray, np.round(out).clip(9, 255)).astype(np.uint8)
        g3 = np.where(gray <= 8, gray, tab[g_loc]).astype(np.uint8)
    else:
        g2 = tab[gray]; out = g2.astype(np.float32); _add_deltas(g2, out, rows, refined_dir, surv, np, cv2)
        g3 = np.where(gray <= 8, gray, np.round(out).clip(9, 255)).astype(np.uint8)
    return lut.colorize(g3, jpeg_quality=95, sampling='444', chroma_down=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True); ap.add_argument('--boxes', required=True); ap.add_argument('--boxes-sha256', required=True)
    ap.add_argument('--segments', required=True); ap.add_argument('--synth', default='runs/synth_keep/aicup_synth/vlm2f_g1')
    ap.add_argument('--ngf', type=int, default=64); ap.add_argument('--nb', type=int, default=6)
    ap.add_argument('--lam-nce', type=float, default=1.0); ap.add_argument('--lam-low', type=float, default=2.0); ap.add_argument('--lam-low-hot', type=float, default=0.25)
    ap.add_argument('--lam-lab', type=float, default=2.0); ap.add_argument('--lam-keep', type=float, default=5.0)
    ap.add_argument('--keep-corr-hot', type=float, default=0.7); ap.add_argument('--keep-corr-norm', type=float, default=0.8); ap.add_argument('--cap-norm', type=float, default=1.2)
    ap.add_argument('--exclude-flights', default='G02', help='標籤判別器真實樣本不用的航次（G02：目視判斷不了的白色團狀光）')
    ap.add_argument('--masks', default='runs/synth_keep/aicup_synth/vlm2f_g1_masks', help='hot_masks_2f.py 的輸出（熱點成分圖層）；空字串＝不用（h3 行為）')
    ap.add_argument('--mask-thr', type=float, default=5.0); ap.add_argument('--adv-in-hot', type=float, default=0.0)
    ap.add_argument('--hot-curve-floor', type=float, default=1.0, help='熱點區對其餘板內的對比，套曲線後不低於輸入的幾倍（h5 1.0；h4 0.8）')
    ap.add_argument('--core-frac', type=float, default=0.5, help='h8：熱點核心＝熱點層強度 ≥ 該列最大值的這個比例（且 > mask-thr）；白色目標只套核心（h7 套整個熱點區連淡邊 → 影格曲線整條上推、板子變亮、出現大片白暈）；0＝用整個熱點區')
    ap.add_argument('--core-target', default='rel', choices=('rel', 'abs'), help='h9：rel＝核心目標＝min(hot-white, 板子套曲線後＋core-jump)（紫板子上的熱點不硬拉到純白）；abs＝h7/h8 一律 hot-white')
    ap.add_argument('--core-jump', type=float, default=0.6, help='h9：核心比板子（套曲線後，[-1,1] 尺度）至少亮這麼多才算達標（上限仍是 hot-white）')
    ap.add_argument('--core-jump-cap', type=float, default=0.8, help='h9：核心比板子最多亮這麼多（擋「紫板子突然一塊白」）；≤0＝不用')
    ap.add_argument('--surv-jump-max', type=float, default=0.0, help='h11：只用在逐張檢查——亮區（核心）套曲線後比板子亮超過這個值（[-1,1] 尺度；0.95≈121 灰階）就不採用，擋「紫板子突然一塊白」；訓練不受影響；0＝不用')
    ap.add_argument('--surv-dark-board', type=float, default=0.0, help='h11 完整版：只用在逐張檢查——板子（扣熱點區、套曲線後）暗於這個灰階、且亮區比板子高出 --surv-dark-jump 以上 → 不用（擋「紫板子突然一團白」；h11 試跑 1 號用整區平均擋不到）；0＝不用')
    ap.add_argument('--surv-dark-jump', type=float, default=0.5)
    ap.add_argument('--frame-local', action=argparse.BooleanOptionalAction, default=True, help='h10：暗框深度量「暗框對緊鄰外圈（外擴 2 px、扣掉亮區）」；h9 量對整片其餘板子——暗框常比其餘板子亮（中位 −8.9 灰階），倍數上限方向顛倒、494 張被刷掉')
    ap.add_argument('--frame-hi', type=float, default=1.2, help='h9：暗框對板子的對比上限＝輸入的這個倍數（2f 尺度與套曲線後都管；h7 只有下限 → 框被加深）；≤0＝不用')
    ap.add_argument('--hot-white', type=float, default=0.82, help='h7：熱點區套曲線後的平均至少到這個值（[-1,1]；0.82≈灰階 232，色盤頂端偏白）——段 0 每張等化，最熱處落在色盤頂端＝白；−1＝不用')
    ap.add_argument('--pair-tie', action=argparse.BooleanOptionalAction, default=True,
                    help='h6：一次訓練同一對（同影格的熱點列＋正常列）；兩列都可整體變暗（--lam-low-pair），但熱點列熱點區以外的平均變化要和正常列一樣（容許 0.02）')
    ap.add_argument('--lam-low-pair', type=float, default=0.25)
    ap.add_argument('--region-low', action=argparse.BooleanOptionalAction, default=True,
                    help='h5：熱點列的低頻限制和正常列一樣（--lam-low），只有熱點區（外擴 3 px）不鎖；關掉＝h4 行為（整列 --lam-low-hot）')
    ap.add_argument('--iters', type=int, default=8000); ap.add_argument('--bs', type=int, default=24); ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--cpu-check', action='store_true')
    ap.add_argument('--eval-bs', type=int, default=64); ap.add_argument('--norm-real', type=int, default=4000)
    a = ap.parse_args()
    out = (ROOT/'cache/tmp'/f'hotgan2_cpucheck_{a.cfg}') if a.cpu_check else A/'hot_gan_colour'/(a.cfg + ('_smoke' if a.smoke else ''))
    need(not out.exists(), 'exists: ' + str(out))
    sd = (ROOT/a.synth).resolve(); need((sd/'DONE').is_file() and (sd/'manifest.json').is_file(), 'synthetic set incomplete')
    braw = pathlib.Path(a.boxes).read_bytes(); need(hashlib.sha256(braw).hexdigest() == a.boxes_sha256, 'boxes file hash mismatch')
    need(hashlib.sha256((ROOT/LUT_JSON[0]).read_bytes()).hexdigest() == LUT_JSON[1], 'Ironbow LUT changed')
    sys.path.insert(0, str(ROOT/'code_releases/vlmhn-5bd76ec/src')); sys.path.insert(0, str(ROOT/'envs/vlm_adapter_libs_0171')); sys.path.insert(0, str(HERE))
    import cv2
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.utils import spectral_norm as SN
    from spkit.data.ironbow import IronbowLUT, render_he_pseudocolor
    from spkit.data.labelme import load_train_gt
    from spkit.data.splits import load_groups
    import hot_gan_colour as hgc
    lut = IronbowLUT.load(str(ROOT/LUT_JSON[0]), fast=True); lut.mode = 'nearest'
    out.mkdir(parents=True); log_f = open(out/'train.log', 'a', encoding='utf-8')

    def log(*s):
        m = time.strftime('%H:%M:%S') + ' ' + ' '.join(str(x) for x in s); print(m, file=log_f, flush=True); print(m, flush=True)

    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = 'cpu' if a.cpu_check else 'cuda'; cuda = dev == 'cuda'; rng = np.random.default_rng(12345)
    # ---- 合成（2f 尺度灰階）----
    rows = json.loads((sd/'manifest.json').read_bytes())['rows']
    if a.cpu_check: rows = [r for r in rows if r['pair'] < 12]; a.bs = 6; a.norm_real = 64
    frames = {}; fkeys = []
    for r in rows:
        if r['frame'] not in frames:
            g = cv2.imread(str(sd/r['frame']), cv2.IMREAD_GRAYSCALE); need(g is not None, 'unreadable ' + r['frame']); frames[r['frame']] = g; fkeys.append(r['frame'])
    S = np.stack([rect_gray(frames[r['frame']], r['quad'], np, cv2) for r in rows]); L = np.array([1 if r['label'] == 'hotspot' else 0 for r in rows], np.int64)
    fidx = np.array([fkeys.index(r['frame']) for r in rows]); SQ = np.stack([frame_q(frames[k], np) for k in fkeys])
    if a.masks:
        mp = ROOT/a.masks; need((mp/'DONE').is_file() and (mp/'layers.npz').is_file(), 'hotspot masks missing: run tools/hot_masks_2f.py first')
        hl = np.load(mp/'layers.npz')['hot']; need(hl.shape[0] == len(json.loads((sd/'manifest.json').read_bytes())['rows']), 'mask rows differ from manifest')
        LAY = np.stack([hl[int(r['row'])].astype(np.float32) for r in rows]); LAY[L == 0] = 0.
        MB = LAY > a.mask_thr; MR = LAY < -a.mask_thr
        MC = (LAY >= np.maximum(a.mask_thr, a.core_frac*LAY.max((1, 2), keepdims=True))) & MB if a.core_frac > 0 else MB.copy()
    else:
        MB = np.zeros(S.shape, bool); MR = np.zeros(S.shape, bool); MC = np.zeros(S.shape, bool)
    # ---- 測試段 0（偽彩色，不讀標註）----
    seg0 = {f for s in json.loads(pathlib.Path(a.segments).read_bytes()) if s['seg'] == 0 for f in s['frames']}
    boxes = json.loads(braw); keys = sorted(k for k in boxes if '/IR/' in k and pathlib.Path(k).stem in seg0)
    if a.cpu_check: keys = keys[:6]
    hold = set(rng.choice(keys, size=max(1, len(keys)//5), replace=False).tolist()); RQ = []; Rc, Rf, Hc = [], [], []
    for fi, k in enumerate(keys):
        img = cv2.imread(str(TEST/k), cv2.IMREAD_COLOR); need(img is not None and not (img[..., 0] == img[..., 1]).all(), 'not a colour seg0 frame ' + k)
        RQ.append(frame_q(lut.to_gray(img), np))
        for o in boxes[k]:
            c_ = hgc.rectify(img, o['points'], np, cv2)
            if k in hold: Hc.append(c_)
            else: Rc.append(c_); Rf.append(fi)
    RQ = np.stack(RQ); Rc = np.stack(Rc); Rf = np.array(Rf); Hc = np.stack(Hc)
    train_frames = np.array(sorted({int(f) for f in Rf}))
    # ---- 官方訓練集模組＋真標籤，經 2f 同一套段 0 成像（標籤判別器的真實樣本）----
    tr = ROOT/'data/train/9_16_train_set/train'; gt = load_train_gt(str(tr), modalities=('IR',))
    groups = load_groups(str(ROOT/'data/supplement/SolarDefectDataset_supplement/train_groups.csv')); excl = set(a.exclude_flights.split(',')) if a.exclude_flights else set()
    okf = lambda k: groups.get(pathlib.Path(k).stem) not in excl
    th = [(k, j) for k, v in sorted(gt.items()) if okf(k) for j, o in enumerate(v) if o['label'] == 'hotspot' and len(o['points']) >= 2]
    tn = [(k, j) for k, v in sorted(gt.items()) if okf(k) for j, o in enumerate(v) if o['label'] == 'solar_panel' and len(o['points']) >= 2]
    if a.cpu_check: th, tn = th[:16], tn[:200]
    tn = [tn[i] for i in sorted(rng.choice(len(tn), min(len(tn), a.norm_real), replace=False))]

    def quad4(o):
        q = np.asarray(o['points'], np.float32)
        if len(q) == 2:
            (x0, y0), (x1, y1) = q.min(0), q.max(0); q = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
        return q

    def render2f(k):
        """同 vlm_synth_2f：整張縮到模組長邊中位 61 px（只縮不放）→ 段 0 式成像 → 查表轉灰階。回傳 (灰階, 偽彩色, sx, sy)。"""
        g0 = cv2.imread(str(tr/'IR/image'/pathlib.Path(k).name), cv2.IMREAD_GRAYSCALE); need(g0 is not None, 'unreadable ' + k)
        longs = []
        for o in gt[k]:
            if len(o['points']) < 2: continue
            oq = hgc.rect_transform(quad4(o), np, cv2)[0]; longs.append((np.linalg.norm(oq[2] - oq[1]) + np.linalg.norm(oq[0] - oq[3]))/2)
        s = min(1.0, 61.0/float(np.median(longs))) if longs else 1.0; H, W = g0.shape
        G1 = cv2.resize(g0, (max(1, int(round(W*s))), max(1, int(round(H*s)))), interpolation=cv2.INTER_AREA) if s < 1.0 else g0
        col = render_he_pseudocolor(G1, lut.palette, 95, 4); return lut.to_gray(col), col, G1.shape[1]/W, G1.shape[0]/H

    need_by_frame = {}
    for lab, lst in ((1, th), (0, tn)):
        for k, j in lst: need_by_frame.setdefault(k, []).append((lab, j))
    O, OL, off_tiles = [], [], []
    for k in sorted(need_by_frame):
        g_r, col_r, sx, sy = render2f(k)
        for lab, j in need_by_frame[k]:
            q = quad4(gt[k][j])*np.array([sx, sy], np.float32); O.append(rect_gray(g_r, q, np, cv2)); OL.append(lab)
            if lab == 1 and sum(1 for t_ in off_tiles if groups.get(pathlib.Path(t_[0]).stem) == groups.get(pathlib.Path(k).stem)) < 4: off_tiles.append((k, col_r, q))   # 每航次最多 4 片
    O = np.stack(O); OL = np.array(OL, np.int64)
    log('synth', S.shape, 'hot', int(L.sum()), 'frames', len(fkeys), '| seg0 colour train', Rc.shape, 'holdout', Hc.shape, 'frames', len(keys),
        '| official (2f seg0 render, excl', sorted(excl), ') hot', int(OL.sum()), 'normal', int((OL == 0).sum()))
    T = lambda arr: torch.from_numpy(np.ascontiguousarray(arr)).to(dev)
    St, Lt, SQt, Fid = T(S), T(L), T(SQ), T(fidx); Rct, Rft, RQt = T(Rc), T(Rf), T(RQ); Ot, OLt = T(O), T(OL); TFR = T(train_frames)
    MBt, MRt, MCt = T(MB), T(MR), T(MC)
    _bp = {}
    for i_, r_ in enumerate(rows): _bp.setdefault(r_['pair'], {})[r_['label']] = i_
    PAIRS = np.array([(v['hotspot'], v['solar_panel']) for v in _bp.values() if 'hotspot' in v and 'solar_panel' in v and rows[v['hotspot']]['frame'] == rows[v['solar_panel']]['frame']], np.int64)
    need(len(PAIRS) > 0 or not a.pair_tie, 'no hot/normal pairs in the same frame')
    PHt, PNt = T(PAIRS[:, 0]), T(PAIRS[:, 1])
    log('pairs (hot+normal same frame):', len(PAIRS), '| pair tie', a.pair_tie)
    log('hotspot masks:', 'on' if a.masks else 'off', '| hot rows with bright mask', int((MB.reshape(len(MB), -1).any(1) & (L == 1)).sum()), 'of', int(L.sum()),
        '| bright area median', round(float(np.median(MB[L == 1].reshape(int(L.sum()), -1).mean(1))) if L.sum() else 0., 4),
        '| with dark frame', int((MR.reshape(len(MR), -1).any(1) & (L == 1)).sum()))
    tab = torch.tensor(lut.palette[lut.gray_to_index[np.arange(256)]], dtype=torch.float32, device=dev)   # 256×3 BGR

    def g2t(u8): return (u8.float()/127.5 - 1.0).unsqueeze(1)
    def c2t(u8): return (u8.float()/127.5 - 1.0).permute(0, 3, 1, 2)
    def blackg(u8): return (u8 <= 8).unsqueeze(1)
    def sclip(z):
        az = z.abs(); return torch.where(az <= 0.8, z, z.sign()*(0.8 + 0.2*torch.tanh((az - 0.8)/0.2)))

    def colourise(y, blk):
        """可微分套色：灰階 y∈[−1,1] → 色盤線性內插（BGR）→ 色度降到 1/4 再放大（亮度不動）；外面維持黑。"""
        v = ((y + 1)*127.5).clamp(0, 255); i0 = v.floor().clamp(0, 254); f = v - i0; i0 = i0.long().squeeze(1)
        c = tab[i0]*(1 - f.squeeze(1)).unsqueeze(-1) + tab[i0 + 1]*f.squeeze(1).unsqueeze(-1)
        c = c.permute(0, 3, 1, 2)/127.5 - 1.0
        b_, g_, r_ = c[:, 0:1], c[:, 1:2], c[:, 2:3]
        Y = .299*r_ + .587*g_ + .114*b_; Cr = (r_ - Y)*.713; Cb = (b_ - Y)*.564
        dn = lambda t: F.interpolate(F.avg_pool2d(t, 4), size=t.shape[-2:], mode='bilinear', align_corners=False)
        Cr, Cb = dn(Cr), dn(Cb); r2 = Y + Cr/.713; b2 = Y + Cb/.564; g2 = (Y - .299*r2 - .114*b2)/.587
        c = torch.cat([b2, g2, r2], 1).clamp(-1, 1)
        return torch.where(blk.expand_as(c), torch.full_like(c, -1.), c)

    def zpeak(y, blk):
        w = (~blk).float(); flat = y.flatten(1); wf = w.flatten(1); n = wf.sum(1).clamp_min(1.)
        mu = (flat*wf).sum(1)/n; sd = ((((flat - mu[:, None])**2)*wf).sum(1)/n).clamp_min(1e-6).sqrt()
        k = max(1, int(.02*flat.shape[1])); top = torch.topk(torch.where(wf > 0, flat, torch.full_like(flat, -9.)), k, dim=1).values.mean(1)
        return (top - mu)/sd

    def corr_mod(a_, b_, blk):
        w = (~blk).float(); n = w.sum((1, 2, 3)).clamp_min(1.)
        ca = (a_ - ((a_*w).sum((1, 2, 3))/n)[:, None, None, None])*w; cb = (b_ - ((b_*w).sum((1, 2, 3))/n)[:, None, None, None])*w
        return (ca*cb).sum((1, 2, 3))/((ca**2).sum((1, 2, 3))*(cb**2).sum((1, 2, 3))).clamp_min(1e-10).sqrt()

    def norm_mod(y, blk):
        w = (~blk).float(); n = w.sum((2, 3), keepdim=True).clamp_min(1.); mu = (y*w).sum((2, 3), keepdim=True)/n
        sd = ((((y - mu)**2)*w).sum((2, 3), keepdim=True)/n).clamp_min(1e-6).sqrt(); return torch.where(blk, torch.zeros_like(y), ((y - mu)/sd).clamp(-4, 4))

    class Curve(nn.Module):
        def __init__(s):
            super().__init__(); s.m = nn.Sequential(nn.Linear(2*len(QS), 64), nn.ReLU(True), nn.Linear(64, 64), nn.ReLU(True), nn.Linear(64, K))
            nn.init.zeros_(s.m[-1].weight); nn.init.zeros_(s.m[-1].bias)
        def inc(s, rq, sq): return F.softplus(s.m(torch.cat([rq, sq], 1)) + 0.5413)            # softplus(0.5413)=1 → 初始為恆等
        def forward(s, x, blk, rq, sq):
            inc = s.inc(rq, sq); knots = torch.cat([torch.zeros_like(inc[:, :1]), inc.cumsum(1)], 1); knots = knots/knots[:, -1:]*2 - 1
            t = ((x + 1)/2*K).clamp(0, K - 1e-4); i = t.floor().long(); fr = t - i.float()
            kb = knots[:, None, None, :].expand(-1, x.shape[2], x.shape[3], -1)
            y = (kb.gather(3, i.squeeze(1).unsqueeze(-1)).squeeze(-1)*(1 - fr.squeeze(1)) + kb.gather(3, (i + 1).squeeze(1).unsqueeze(-1)).squeeze(-1)*fr.squeeze(1)).unsqueeze(1)
            return torch.where(blk, x, y), inc

    class ResF(nn.Module):
        def __init__(s, c):
            super().__init__(); s.c1 = nn.Conv2d(c, c, 3); s.c2 = nn.Conv2d(c, c, 3); s.n1 = nn.InstanceNorm2d(c); s.n2 = nn.InstanceNorm2d(c)
            s.f1 = nn.Embedding(2, 2*c); s.f2 = nn.Embedding(2, 2*c)
            for e in (s.f1, s.f2): nn.init.zeros_(e.weight)
        def film(s, h, e, lab): g, b = e(lab).chunk(2, 1); return h*(1 + g[:, :, None, None]) + b[:, :, None, None]
        def forward(s, x, lab):
            h = F.relu(s.film(s.n1(s.c1(F.pad(x, (1, 1, 1, 1), mode='reflect'))), s.f1, lab))
            return x + s.film(s.n2(s.c2(F.pad(h, (1, 1, 1, 1), mode='reflect'))), s.f2, lab)

    class Local(nn.Module):
        def __init__(s, ngf, nb):
            super().__init__()
            s.e0 = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(1, ngf, 7), nn.InstanceNorm2d(ngf, affine=True), nn.ReLU(True))
            s.e1 = nn.Sequential(nn.Conv2d(ngf, ngf*2, 3, 2, 1), nn.InstanceNorm2d(ngf*2, affine=True), nn.ReLU(True))
            s.e2 = nn.Sequential(nn.Conv2d(ngf*2, ngf*4, 3, 2, 1), nn.InstanceNorm2d(ngf*4, affine=True), nn.ReLU(True))
            s.res = nn.ModuleList([ResF(ngf*4) for _ in range(nb)]); s.nb = nb
            s.dec = nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'), nn.ReflectionPad2d(1), nn.Conv2d(ngf*4, ngf*2, 3), nn.InstanceNorm2d(ngf*2, affine=True), nn.ReLU(True),
                                  nn.Upsample(scale_factor=2, mode='nearest'), nn.ReflectionPad2d(1), nn.Conv2d(ngf*2, ngf, 3), nn.InstanceNorm2d(ngf, affine=True), nn.ReLU(True),
                                  nn.ReflectionPad2d(3), nn.Conv2d(ngf, 1, 7))
        def feats(s, x, lab):
            f0 = s.e0(x); f1 = s.e1(f0); h = s.e2(f1); fs = [f0, f1, h]
            for i, m in enumerate(s.res):
                h = m(h, lab)
                if i in (s.nb//2, s.nb - 1): fs.append(h)
            return h, fs

    class Gen(nn.Module):
        """h3：先在 2f 尺度上修（x'），再套影格曲線（y）。"""
        def __init__(s, ngf, nb): super().__init__(); s.c = Curve(); s.l = Local(ngf, nb)
        def forward(s, x, blk, lab, rq, sq):
            h, fs = s.l.feats(x, lab); xl = torch.where(blk, x, sclip(x + torch.tanh(s.l.dec(h))))
            y, inc = s.c(xl, blk, rq, sq)
            return y, xl, fs, inc

    def d_net(inc, ndf=64, nl=3):
        Ls = [SN(nn.Conv2d(inc, ndf, 4, 2, 1)), nn.LeakyReLU(.2, True)]; c = ndf
        for _ in range(1, nl): Ls += [SN(nn.Conv2d(c, min(c*2, 512), 4, 2, 1)), nn.LeakyReLU(.2, True)]; c = min(c*2, 512)
        return nn.Sequential(*Ls, SN(nn.Conv2d(c, c, 3, 1, 1)), nn.LeakyReLU(.2, True), SN(nn.Conv2d(c, 1, 3, 1, 1)))

    class DC(nn.Module):
        """偽彩色判別器：影像＋影格分位數（9 個常數通道），兩個尺度。"""
        def __init__(s): super().__init__(); s.d1 = d_net(3 + len(QS)); s.d2 = d_net(3 + len(QS))
        def forward(s, x, q):
            z = torch.cat([x, q[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])], 1); return [s.d1(z), s.d2(F.avg_pool2d(z, 2))]

    class DL(nn.Module):
        """標籤判別器：每片標準化後的 2f 尺度灰階＋標籤通道。"""
        def __init__(s): super().__init__(); s.d = d_net(2, ndf=32, nl=3)
        def forward(s, xn, lab): return [s.d(torch.cat([xn, lab.float()[:, None, None, None].expand(-1, 1, xn.shape[2], xn.shape[3])], 1))]

    class Head(nn.Module):
        def __init__(s, c, d=256): super().__init__(); s.m = nn.Sequential(nn.Linear(c, d), nn.ReLU(True), nn.Linear(d, d))
        def forward(s, x): return F.normalize(s.m(x), dim=1)

    G = Gen(a.ngf, a.nb).to(dev); Dc = DC().to(dev); Dl = DL().to(dev)
    with torch.no_grad(): _, fs0 = G.l.feats(torch.zeros(1, 1, PH, PW, device=dev), torch.zeros(1, dtype=torch.long, device=dev))
    H = nn.ModuleList([Head(f.shape[1]) for f in fs0]).to(dev)
    G_ema = Gen(a.ngf, a.nb).to(dev); G_ema.load_state_dict(G.state_dict()); G_ema.eval()
    for p in G_ema.parameters(): p.requires_grad_(False)
    optG = torch.optim.Adam(list(G.parameters()) + list(H.parameters()), lr=a.lr, betas=(.5, .999))
    optD = torch.optim.Adam(list(Dc.parameters()) + list(Dl.parameters()), lr=a.lr, betas=(.5, .999))

    def patch_nce(fx, fy, n=256, tau=.07):
        loss = 0.
        for l, (a_, b_) in enumerate(zip(fx, fy)):
            B_, C_, h_, w_ = a_.shape; idx = torch.randint(0, h_*w_, (n,), device=dev)
            qa = a_.flatten(2)[:, :, idx].permute(0, 2, 1).reshape(-1, C_); qb = b_.flatten(2)[:, :, idx].permute(0, 2, 1).reshape(-1, C_)
            za = H[l](qa).detach().view(B_, n, -1); zb = H[l](qb).view(B_, n, -1)
            loss = loss + F.cross_entropy((torch.bmm(zb, za.transpose(1, 2))/tau).reshape(-1, n), torch.arange(n, device=dev).repeat(B_))
        return loss/len(fx)

    gk = torch.tensor([math.exp(-(i - 6)**2/(2*2.**2)) for i in range(13)], device=dev); gk = gk/gk.sum()
    def blur(x):
        x = F.conv2d(F.pad(x, (6, 6, 0, 0), mode='reflect'), gk.view(1, 1, 1, 13)); return F.conv2d(F.pad(x, (0, 0, 6, 6), mode='reflect'), gk.view(1, 1, 13, 1))

    def finite_step(opt, params, loss):
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss): return False
        loss.backward(); gn = torch.nn.utils.clip_grad_norm_(params, 1e3)
        if not torch.isfinite(gn): opt.zero_grad(set_to_none=True); return False
        opt.step(); return True

    def regions(blk, mb, mr):
        """熱點列的三區：亮區 B、暗框 Rg、其餘板內 O（都只算非黑像素）。"""
        inb = (~blk).float(); return mb*inb, mr*inb, inb*(1 - mb)*(1 - mr)

    def rmean(t, w): return (t*w).sum((1, 2, 3))/w.sum((1, 2, 3)).clamp_min(1.)

    def hot_keep(x, xl, y, blk, mb, mr, mc):
        """h4 熱點保護：B 不准變暗、B 對 O 的對比不准變小（2f 尺度）、套曲線後不低於 0.8 倍、暗框對 O 的對比不低於 0.7 倍。"""
        B, Rg, Om = regions(blk, mb, mr); hasB = (B.sum((1, 2, 3)) > 0).float(); hasR = (Rg.sum((1, 2, 3)) > 0).float()
        cBi = rmean(x, B) - rmean(x, Om); cBo = rmean(xl, B) - rmean(xl, Om); cBy = rmean(y, B) - rmean(y, Om)
        cRi = rmean(x, Om) - rmean(x, Rg); cRo = rmean(xl, Om) - rmean(xl, Rg)
        if a.frame_local:   # h10：暗框對緊鄰外圈的深度（輸入為正才管）
            band = F.max_pool2d(Rg, 5, 1, 2)*(1 - Rg)*(1 - B)*(~blk).float()
            dRi = rmean(x, band) - rmean(x, Rg); dRo = rmean(xl, band) - rmean(xl, Rg); wR = hasR*((band.sum((1, 2, 3)) > 0) & (dRi > 0.005)).float()
            fr_lo = wR*F.relu(0.7*dRi - dRo)
        else: fr_lo = hasR*F.relu(0.7*cRi - cRo)
        term = hasB*(F.relu(cBi - cBo) + F.relu(a.hot_curve_floor*cBi - cBy) + F.relu(rmean(x, B) - rmean(xl, B) - 0.03)) + fr_lo
        if a.hot_white > -1:   # h7：熱點要接近色盤頂端（白）；h8 只套核心（熱點層強度 ≥ 該列最大值一半），淡邊與光暈不強迫變白
            C = mc*(~blk).float(); hasC = (C.sum((1, 2, 3)) > 0).float(); core_y = rmean(y, C); board_y = rmean(y, Om)
            if a.core_target == 'rel': tgt = torch.clamp(board_y.detach() + a.core_jump, max=a.hot_white)   # h9：板子不跟著被往下推（目標用 detach 的板子亮度）
            else: tgt = torch.full_like(core_y, a.hot_white)
            term = term + hasC*F.relu(tgt - core_y)
            if a.core_jump_cap > 0: term = term + hasC*F.relu(core_y - board_y - a.core_jump_cap)   # h9：核心和板子的落差有上限（板子可被往上拉、核心可被往下壓）
        if a.frame_hi > 0 and a.frame_local:   # h10：暗框對緊鄰外圈不准比輸入深太多（2f 尺度與套曲線後）
            dRy = rmean(y, band) - rmean(y, Rg)
            term = term + wR*(F.relu(dRo - a.frame_hi*dRi - 0.02) + F.relu(dRy - a.frame_hi*dRi - 0.02))
        elif a.frame_hi > 0:   # h9（對整片其餘板子；暗框比其餘亮時方向顛倒，留作對照）
            cRy = rmean(y, Om) - rmean(y, Rg)
            term = term + hasR*(F.relu(cRo - a.frame_hi*cRi - 0.02) + F.relu(cRy - a.frame_hi*cRi - 0.02))
        return term.sum()/hasB.sum().clamp_min(1.), cBi, cBo, cBy, hasB

    def dc_w(mb, mr, o_):
        """偽彩色判別器輸出格的權重：熱點列碰到 B／Rg（含相鄰一格）乘 adv_in_hot。"""
        c = F.max_pool2d(F.adaptive_max_pool2d((mb + mr).clamp(max=1.), o_.shape[-2:]), 3, 1, 1); return 1. - (1. - a.adv_in_hot)*c

    peak = (lambda: torch.cuda.max_memory_allocated()/2**30) if cuda else (lambda: 0.)
    iters = 2 if a.cpu_check else (a.smoke or a.iters); t0 = time.time(); skipped = 0
    if cuda: torch.cuda.reset_peak_memory_stats()
    for it in range(1, iters + 1):
        lr = a.lr*(1. if it < iters//2 else max(0., 2*(1 - it/iters)))
        for o in (optG, optD):
            for g_ in o.param_groups: g_['lr'] = lr
        if a.pair_tie: pj = torch.randint(0, len(PHt), (max(1, a.bs//2),), device=dev); ii = torch.cat([PHt[pj], PNt[pj]])   # 前半熱點列、後半同對的正常列
        else: ii = torch.randint(0, St.shape[0], (a.bs,), device=dev)
        u8 = St[ii]; x = g2t(u8); blk = blackg(u8); lab = Lt[ii]; sq = SQt[Fid[ii]]
        mb = MBt[ii].unsqueeze(1).float(); mr = MRt[ii].unsqueeze(1).float(); mc = MCt[ii].unsqueeze(1).float()
        rq = RQt[TFR[torch.randint(0, TFR.shape[0], (a.bs,), device=dev)]]
        y, xl, fx, _ = G(x, blk, lab, rq, sq); yc = colourise(y, blk); xln = norm_mod(xl, blk)
        ri = torch.randint(0, Rct.shape[0], (a.bs,), device=dev); xr = c2t(Rct[ri]); rqr = RQt[Rft[ri]]
        oi = torch.randint(0, Ot.shape[0], (a.bs,), device=dev); ou = Ot[oi]; xo = norm_mod(g2t(ou), blackg(ou)); lo = OLt[oi]
        dl_ = 0.
        for o_r, o_f in zip(Dc(xr, rqr), Dc(yc.detach(), rq)):
            w_ = dc_w(mb, mr, o_f); dl_ = dl_ + F.relu(1 - o_r).mean() + (F.relu(1 + o_f)*w_).sum()/w_.sum().clamp_min(1.)
        for o_r, o_f in zip(Dl(xo, lo), Dl(xln.detach(), lab)): dl_ = dl_ + a.lam_lab*(F.relu(1 - o_r).mean() + F.relu(1 + o_f).mean())
        okD = finite_step(optD, list(Dc.parameters()) + list(Dl.parameters()), dl_)
        adv = 0.
        for o_ in Dc(yc, rq): w_ = dc_w(mb, mr, o_); adv = adv - (o_*w_).sum()/w_.sum().clamp_min(1.)
        adv = adv - a.lam_lab*sum(o_.mean() for o_ in Dl(xln, lab))
        _, fy = G.l.feats(xl, lab); nce = patch_nce(fx, fy)
        hot = lab == 1; hotf = hot.float(); normf = (~hot).float()
        ld = (blur(xl) - blur(x)).abs(); lowd = ld.mean((1, 2, 3))
        if a.pair_tie:   # h6：兩列都可整體變暗（熱點區不鎖）；整體變化由下面的成對綁定拉齊
            free = F.max_pool2d((mb + mr).clamp(max=1.), 7, 1, 3)
            low = (ld*a.lam_low_pair*(1 - free)).mean((1, 2, 3)).mean()
        elif a.region_low:   # h5：熱點列只有熱點區（外擴 3 px）不鎖，其餘和正常列同一個低頻限制 → 板子整體亮度只靠影格曲線改，熱點列和同影格的正常列一起變
            free = F.max_pool2d((mb + mr).clamp(max=1.), 7, 1, 3)
            low = (ld*a.lam_low*(1 - free)).mean((1, 2, 3)).mean()
        else:
            low = (lowd*torch.where(hot, torch.full_like(lowd, a.lam_low_hot), torch.full_like(lowd, a.lam_low))).mean()
        cr = corr_mod(xl, x, blk); z0 = zpeak(x, blk).detach(); z1 = zpeak(xl, blk)
        hk, cBi, cBo, cBy, hasB = hot_keep(x, xl, y, blk, mb, mr, mc)
        tie = torch.zeros((), device=dev)
        if a.pair_tie:   # 熱點列熱點區以外的平均變化 ＝ 同對正常列整片的平均變化（2f 尺度）
            _, _, Oall = regions(blk, mb, mr); dO = rmean(xl, Oall) - rmean(x, Oall); npj = len(pj)
            tie = F.relu((dO[:npj] - dO[npj:]).abs() - 0.02).mean(); hk = hk + tie
        keep = ((F.relu(a.keep_corr_hot - cr)*hotf).sum()/hotf.sum().clamp_min(1.)
                + ((F.relu(a.keep_corr_norm - cr) + F.relu(z1 - a.cap_norm*z0))*normf).sum()/normf.sum().clamp_min(1.) + hk)
        gl = adv + a.lam_nce*nce + low + a.lam_keep*keep
        okG = finite_step(optG, list(G.parameters()) + list(H.parameters()), gl)
        if not (okD and okG):
            skipped += 1; log(f'it {it} non-finite: skipped (D ok={okD}, G ok={okG}), total {skipped}'); need(skipped <= 50, 'too many non-finite steps')
        with torch.no_grad():
            need(all(torch.isfinite(p_).all() for p_ in G.parameters()), f'generator weights became non-finite at it {it}')
            dcy = .999 if it > 1000 else 0.
            for pe, pg in zip(G_ema.parameters(), G.parameters()): pe.mul_(dcy).add_(pg.detach(), alpha=1 - dcy)
            for be, bg in zip(G_ema.buffers(), G.buffers()): be.copy_(bg)
        if it % 200 == 0 or it == 1:
            mh = lambda t: t[hot].mean().item() if hot.any() else 0.; mn = lambda t: t[~hot].mean().item() if (~hot).any() else 0.
            hb = hasB > 0; mB = lambda t: t[hb].mean().item() if hb.any() else 0.
            log(f'it {it} D {dl_.item():.3f} adv {adv.item():.3f} nce {nce.item():.3f} low {low.item():.4f} keep {keep.item():.3f} hotkeep {hk.item():.3f} tie {tie.item():.3f} corr hot/norm {mh(cr):.2f}/{mn(cr):.2f} '
                f'lowd hot/norm {mh(lowd):.3f}/{mn(lowd):.3f} hot-region contrast in/out/curve {mB(cBi):.3f}/{mB(cBo):.3f}/{mB(cBy):.3f} lr {lr:.2e} {(time.time() - t0)/it:.3f}s/it peak_GiB {peak():.2f}')
    torch.save(G_ema.state_dict(), out/'G_ema.pt'); log('train done', round(time.time() - t0, 1), 's')
    if cuda:
        del optG, optD, Dc, Dl, H; torch.cuda.empty_cache(); log('after train: reserved_GiB', round(torch.cuda.memory_reserved()/2**30, 2))

    # ---- 精修：每張合成影格配一張段 0 參考影格（固定亂數），整張共用曲線；refined＝x'（2f 尺度）----
    rr = np.random.default_rng(2024); ref_of = {k: int(rr.choice(train_frames)) for k in fkeys}
    tfs = {'__meta__': {'order': 'local_then_curve'}}; ref_out = np.zeros_like(S); zin = np.zeros(len(S)); zout = np.zeros(len(S)); crs = np.zeros(len(S))
    dRi_ = np.zeros(len(S)); dRo_ = np.zeros(len(S)); dRy_ = np.zeros(len(S)); wR_ = np.zeros(len(S), bool); cRi_ = np.zeros(len(S)); cRo_ = np.zeros(len(S)); cRy_ = np.zeros(len(S)); hasR_ = np.zeros(len(S), bool); mCy_ = np.zeros(len(S)); mOy_ = np.zeros(len(S)); hasC_ = np.zeros(len(S), bool); mBy_ = np.zeros(len(S)); cBi_ = np.zeros(len(S)); cBo_ = np.zeros(len(S)); cBy_ = np.zeros(len(S)); mBi_ = np.zeros(len(S)); mBo_ = np.zeros(len(S)); mOi_ = np.zeros(len(S)); mOo_ = np.zeros(len(S)); hasB_ = np.zeros(len(S), bool)
    with torch.no_grad():
        for i0 in range(0, len(S), a.eval_bs):
            sl = slice(i0, i0 + a.eval_bs); u8 = T(S[sl]); x = g2t(u8); blk = blackg(u8); lab = T(L[sl])
            fk = [fkeys[int(f)] for f in fidx[sl]]; rq = RQt[torch.as_tensor([ref_of[k] for k in fk], device=dev)]; sq = SQt[T(fidx[sl])]
            y, xl, _, inc = G_ema(x, blk, lab, rq, sq)
            ref_out[sl] = ((xl.squeeze(1) + 1)*127.5).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            zin[sl] = zpeak(x, blk).cpu().numpy(); zout[sl] = zpeak(xl, blk).cpu().numpy(); crs[sl] = corr_mod(xl, x, blk).cpu().numpy()
            B_, R_, O_ = regions(blk, MBt[sl].unsqueeze(1).float(), MRt[sl].unsqueeze(1).float())
            cRi_[sl] = (rmean(x, O_) - rmean(x, R_)).cpu().numpy(); cRo_[sl] = (rmean(xl, O_) - rmean(xl, R_)).cpu().numpy(); cRy_[sl] = (rmean(y, O_) - rmean(y, R_)).cpu().numpy(); hasR_[sl] = (R_.sum((1, 2, 3)) > 0).cpu().numpy()
            bd_ = F.max_pool2d(R_, 5, 1, 2)*(1 - R_)*(1 - B_)*(~blk).float(); dRi_[sl] = (rmean(x, bd_) - rmean(x, R_)).cpu().numpy(); dRo_[sl] = (rmean(xl, bd_) - rmean(xl, R_)).cpu().numpy()
            dRy_[sl] = (rmean(y, bd_) - rmean(y, R_)).cpu().numpy(); wR_[sl] = ((R_.sum((1, 2, 3)) > 0) & (bd_.sum((1, 2, 3)) > 0)).cpu().numpy()
            cBi_[sl] = (rmean(x, B_) - rmean(x, O_)).cpu().numpy(); cBo_[sl] = (rmean(xl, B_) - rmean(xl, O_)).cpu().numpy(); cBy_[sl] = (rmean(y, B_) - rmean(y, O_)).cpu().numpy()
            mBy_[sl] = rmean(y, B_).cpu().numpy(); mBi_[sl] = rmean(x, B_).cpu().numpy(); mBo_[sl] = rmean(xl, B_).cpu().numpy(); mOi_[sl] = rmean(x, O_).cpu().numpy(); mOo_[sl] = rmean(xl, O_).cpu().numpy()
            hasB_[sl] = (B_.sum((1, 2, 3)) > 0).cpu().numpy()
            C_ = MCt[sl].unsqueeze(1).float()*(~blk).float(); mCy_[sl] = rmean(y, C_).cpu().numpy(); hasC_[sl] = (C_.sum((1, 2, 3)) > 0).cpu().numpy(); mOy_[sl] = rmean(y, O_).cpu().numpy()
            for k, iv in zip(fk, inc.cpu().numpy()):
                if k not in tfs: tfs[k] = {'table': curve_table(iv, np).tolist(), 'ref': keys[ref_of[k]]}
    need(np.isfinite(zout).all() and float(ref_out.mean()) > 1.0, 'refined outputs non-finite or black; not saving')
    (out/'refined').mkdir(); surv = {}
    for i, r in enumerate(rows):
        name = f'{int(r["row"]):05d}.png'; need(cv2.imwrite(str(out/'refined'/name), ref_out[i]), 'png write failed')
        ratio = float(zout[i]/max(zin[i], 1e-3))
        hot_ok = (not hasB_[i]) or (cBo_[i] >= 0.8*cBi_[i] and cBy_[i] >= 0.8*a.hot_curve_floor*cBi_[i] and mBo_[i] >= mBi_[i] - 0.06)
        if a.frame_hi > 0 and a.frame_local and wR_[i] and dRi_[i] > 0.005 and dRy_[i] > 1.5*dRi_[i] + 0.03: hot_ok = False   # h10：暗框對緊鄰外圈，套曲線後比輸入深 1.5 倍以上 → 不用
        elif a.frame_hi > 0 and not a.frame_local and hasR_[i] and cRy_[i] > 1.5*cRi_[i] + 0.03: hot_ok = False   # h9（方向顛倒，留作對照）
        if a.core_jump_cap > 0 and hasC_[i] and mCy_[i] - mOy_[i] > a.core_jump_cap + 0.1: hot_ok = False   # h9：核心比板子亮太多（紫板子突然一塊白）→ 不用
        if a.surv_jump_max > 0 and hasC_[i] and mCy_[i] - mOy_[i] > a.surv_jump_max: hot_ok = False   # h11：只在逐張檢查擋紫板子突然一塊白（訓練照 h7）
        if a.surv_dark_board > 0 and hasC_[i] and (mOy_[i] + 1)*127.5 < a.surv_dark_board and mCy_[i] - mOy_[i] > a.surv_dark_jump: hot_ok = False   # h11 完整版：暗板子上突然一團白
        ok = bool(crs[i] >= 0.6 and hot_ok) if L[i] == 1 else bool(crs[i] >= 0.6 and ratio <= 1.3)
        surv[name] = {'label': r['label'], 'corr': float(crs[i]), 'z_in': float(zin[i]), 'z_out': float(zout[i]), 'ratio': ratio,
                      'hot_contrast_in': float(cBi_[i]), 'hot_contrast_out': float(cBo_[i]), 'hot_contrast_curve': float(cBy_[i]), 'pass': ok}
    for d_ in (out, out/'refined'): (d_/'transforms.json').write_text(json.dumps(tfs), encoding='utf-8')
    (out/'survival_hot.json').write_text(json.dumps(surv), encoding='utf-8')
    hot_pass = float(np.mean([v['pass'] for v in surv.values() if v['label'] == 'hotspot'])); norm_pass = float(np.mean([v['pass'] for v in surv.values() if v['label'] != 'hotspot']))

    # ---- 評估：最終合成影格的模組小塊（套色後）對 測試段 0 留出 ----
    fr_cache = {}
    def final_frame_of(fkey):
        if fkey not in fr_cache:
            if len(fr_cache) > 64: fr_cache.clear()
            fr_cache[fkey] = gan_frame_v2(frames[fkey], [x for x in rows if x['frame'] == fkey], out/'refined', tfs, surv, lut, np, cv2)
        return fr_cache[fkey]
    ev = np.random.default_rng(7).choice(len(rows), min(1200, len(rows)), replace=False)
    fin = np.stack([hgc.rectify(final_frame_of(rows[i]['frame']), rows[i]['quad'], np, cv2) for i in ev])
    # 同一對（同影格）熱點列減正常列的板內平均（查表灰階）：GAN 前後；h4 量到 175/175 → 151/128（熱點板整片變亮），h5 要接近 0
    def modmean(img, q):
        g_ = lut.to_gray(hgc.rectify(img, q, np, cv2)); return float(g_[g_ > 8].mean()) if (g_ > 8).any() else 0.
    byp = {}
    for r in rows: byp.setdefault(r['pair'], {})[r['label']] = r
    pdiff_b, pdiff_a, pdiff_x = [], [], []; ridx = {(r['pair'], r['label']): i for i, r in enumerate(rows)}
    def modmean_excl(img, q, excl):   # 熱點列：扣掉熱點區（亮區＋暗框，外擴 3 px）後的板內平均
        g_ = lut.to_gray(hgc.rectify(img, q, np, cv2)); w_ = (g_ > 8) & ~excl; return float(g_[w_].mean()) if w_.any() else 0.
    for p_, d_ in list(byp.items())[:600]:
        if 'hotspot' not in d_ or 'solar_panel' not in d_ or d_['hotspot']['frame'] != d_['solar_panel']['frame']: continue
        fb_ = hgc.colour_frame(frames[d_['hotspot']['frame']], lut); fa_ = final_frame_of(d_['hotspot']['frame'])
        pdiff_b.append(modmean(fb_, d_['hotspot']['quad']) - modmean(fb_, d_['solar_panel']['quad'])); pdiff_a.append(modmean(fa_, d_['hotspot']['quad']) - modmean(fa_, d_['solar_panel']['quad']))
        ih = ridx[(p_, 'hotspot')]; ex_ = cv2.dilate((MB[ih] | MR[ih]).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        pdiff_x.append(modmean_excl(fa_, d_['hotspot']['quad'], ex_) - modmean(fa_, d_['solar_panel']['quad']))
    before = np.stack([hgc.rectify(hgc.colour_frame(frames[rows[i]['frame']], lut), rows[i]['quad'], np, cv2) for i in ev])
    hh = Hc[np.random.default_rng(8).choice(len(Hc), min(len(Hc), 2000), replace=False)]
    import timm
    os.environ['HF_HUB_OFFLINE'] = '1'
    dino = timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True, dynamic_img_size=True).to(dev).eval()
    mean = torch.tensor([.485, .456, .406], device=dev).view(1, 3, 1, 1); std = torch.tensor([.229, .224, .225], device=dev).view(1, 3, 1, 1)
    def dfeat(u8):
        res = []
        with torch.no_grad():
            for i in range(0, len(u8), a.eval_bs):
                t = T(u8[i:i+a.eval_bs]).float().div(255).flip(-1).permute(0, 3, 1, 2); t = F.interpolate(t, size=(224, 140), mode='bilinear', align_corners=False)
                res.append(dino.forward_features((t - mean)/std)[:, 0].float())
        return torch.cat(res).cpu().numpy().astype(np.float64)
    def kid(x, y, n_sub=50, m=500):
        d = x.shape[1]; vals = []; r2 = np.random.default_rng(0); m = min(m, len(x) - 1, len(y) - 1)
        for _ in range(n_sub):
            a_ = x[r2.choice(len(x), m, replace=False)]; b_ = y[r2.choice(len(y), m, replace=False)]
            kxx = (a_ @ a_.T/d + 1)**3; kyy = (b_ @ b_.T/d + 1)**3; kxy = (a_ @ b_.T/d + 1)**3
            vals.append((kxx.sum() - np.trace(kxx))/(m*(m - 1)) + (kyy.sum() - np.trace(kyy))/(m*(m - 1)) - 2*kxy.mean())
        return float(np.mean(vals)), float(np.std(vals))
    fh, fb, ff = dfeat(hh), dfeat(before), dfeat(fin)
    q = [5, 25, 50, 75, 95]; mgv = lambda arr: np.array([float(lut.to_gray(x)[lut.to_gray(x) > 8].mean()) if (lut.to_gray(x) > 8).any() else 0. for x in arr])
    mh_, mb_, mf_ = mgv(hh[:600]), mgv(before), mgv(fin); lab_ev = L[ev]
    def p97m50(arr):   # 板內第 97 百分位減中位數（查表灰階）：官方真熱點（2f 段 0 成像）與最終合成用同一把尺
        v = []
        for g_ in arr:
            w_ = g_[g_ > 8]
            if w_.size > 50: v.append(float(np.percentile(w_, 97) - np.percentile(w_, 50)))
        return np.array(v) if v else np.zeros(1)
    po_h, po_n = p97m50(O[OL == 1]), p97m50(O[OL == 0]); pf_h, pf_n = p97m50([lut.to_gray(x_) for x_ in fin[lab_ev == 1]]), p97m50([lut.to_gray(x_) for x_ in fin[lab_ev == 0]])
    selR = hasR_ & (L == 1); selC = hasC_ & (L == 1); jmp = (mCy_ - mOy_)*127.5; selD = wR_ & (dRi_ > 0.005) & (L == 1)
    m = {'cfg': vars(a), 'kid_before': kid(fh, fb), 'kid_after': kid(fh, ff), 'hot_pass_rate': hot_pass, 'normal_pass_rate': norm_pass,
         'corr_hot_median': float(np.median(crs[L == 1])), 'corr_norm_median': float(np.median(crs[L == 0])),
         'hot_region': ({'rows_with_mask': int((hasB_ & (L == 1)).sum()), 'contrast_in_median': float(np.median(cBi_[hasB_ & (L == 1)])), 'contrast_out_median': float(np.median(cBo_[hasB_ & (L == 1)])),
                         'contrast_after_curve_median': float(np.median(cBy_[hasB_ & (L == 1)])), 'bright_after_curve_median_and_q10': [float(np.median(mBy_[hasB_ & (L == 1)])), float(np.percentile(mBy_[hasB_ & (L == 1)], 10))], 'bright_mean_in_out_median': [float(np.median(mBi_[hasB_ & (L == 1)])), float(np.median(mBo_[hasB_ & (L == 1)]))],
                         'rest_of_module_mean_in_out_median': [float(np.median(mOi_[hasB_ & (L == 1)])), float(np.median(mOo_[hasB_ & (L == 1)]))]} if (hasB_ & (L == 1)).any() else None),
         'zpeak_hot_in_out_median': [float(np.median(zin[L == 1])), float(np.median(zout[L == 1]))], 'zpeak_norm_in_out_median': [float(np.median(zin[L == 0])), float(np.median(zout[L == 0]))],
         'module_mean_gray_median': {'seg0_holdout': float(np.median(mh_)), 'hot_before': float(np.median(mb_[lab_ev == 1])), 'hot_after': float(np.median(mf_[lab_ev == 1])),
                                     'norm_before': float(np.median(mb_[lab_ev == 0])), 'norm_after': float(np.median(mf_[lab_ev == 0]))},
         'mean_gray_quantiles': {'q': q, 'seg0_holdout': np.percentile(mh_, q).round(1).tolist(), 'synth_before': np.percentile(mb_, q).round(1).tolist(), 'synth_after': np.percentile(mf_, q).round(1).tolist()},
         'official_render': {'hot': int(OL.sum()), 'normal': int((OL == 0).sum()), 'excluded_flights': sorted(excl)},
         'pair_hot_minus_normal_module_gray': {'n': len(pdiff_a), 'before_median': float(np.median(pdiff_b)) if pdiff_b else None, 'after_median': float(np.median(pdiff_a)) if pdiff_a else None,
                                              'after_q10_q90': [float(np.percentile(pdiff_a, 10)), float(np.percentile(pdiff_a, 90))] if pdiff_a else None,
                                              'after_excl_hotspot_median': float(np.median(pdiff_x)) if pdiff_x else None,
                                              'after_excl_hotspot_q10_q90': [float(np.percentile(pdiff_x, 10)), float(np.percentile(pdiff_x, 90))] if pdiff_x else None},
         'core_after_curve_gray': ({'rows': int((hasC_ & (L == 1)).sum()), 'median': float(np.median((mCy_[hasC_ & (L == 1)] + 1)*127.5)), 'q10': float(np.percentile((mCy_[hasC_ & (L == 1)] + 1)*127.5, 10))} if (hasC_ & (L == 1)).any() else None),
         'board_after_curve_gray_median': {'hot_rest_of_module': float(np.median((mOy_[L == 1] + 1)*127.5)), 'normal_module': float(np.median((mOy_[L == 0] + 1)*127.5))},
         'board_dark_share_lt100': {'seg0_holdout': float(np.mean(mh_ < 100)), 'hot_rest_after_curve': float(np.mean((mOy_[L == 1] + 1)*127.5 < 100)), 'normal_after_curve': float(np.mean((mOy_[L == 0] + 1)*127.5 < 100))},
         'frame_contrast_gray': ({'rows': int(selR.sum()), 'in_out_curve_median': [float(np.median(cRi_[selR]*127.5)), float(np.median(cRo_[selR]*127.5)), float(np.median(cRy_[selR]*127.5))],
                                  'curve_over_in_q50_q90': [float(np.median(cRy_[selR]/np.maximum(cRi_[selR], 1e-3))), float(np.percentile(cRy_[selR]/np.maximum(cRi_[selR], 1e-3), 90))]} if selR.any() else None),
         'frame_local_depth_gray': ({'rows': int(selD.sum()), 'rows_with_frame': int((wR_ & (L == 1)).sum()), 'in_out_curve_median': [float(np.median(dRi_[selD]*127.5)), float(np.median(dRo_[selD]*127.5)), float(np.median(dRy_[selD]*127.5))],
                                     'curve_over_in_q50_q90': [float(np.median(dRy_[selD]/dRi_[selD])), float(np.percentile(dRy_[selD]/dRi_[selD], 90))], 'out_over_in_q90': float(np.percentile(dRo_[selD]/dRi_[selD], 90))} if selD.any() else None),
         'core_minus_board_after_curve_gray': ({'median': float(np.median(jmp[selC])), 'q10': float(np.percentile(jmp[selC], 10)), 'q90': float(np.percentile(jmp[selC], 90))} if selC.any() else None),
         'p97_minus_p50_gray_median_q90': {'official_hot_2f_render': [float(np.median(po_h)), float(np.percentile(po_h, 90))], 'official_normal_2f_render': [float(np.median(po_n)), float(np.percentile(po_n, 90))],
                                          'synth_final_hot': [float(np.median(pf_h)), float(np.percentile(pf_h, 90))], 'synth_final_normal': [float(np.median(pf_n)), float(np.percentile(pf_n, 90))]},
         'gate': 'pass' if hot_pass >= 0.8 and norm_pass >= 0.8 else 'fail', 'peak_GiB': peak(), 'secs': round(time.time() - t0, 1)}
    (out/'metrics.json').write_text(json.dumps(m, indent=1), encoding='utf-8'); log('metrics', json.dumps(m))

    # ---- 目視用的兩區圖：上排真實（官方真熱點經 2f 段 0 成像、不同影格 3 片，測試段 0 隨機 3 片），下排最終合成（熱點 4、正常 2，隨機）----
    from vlm_train_ir_aug import crop
    rr2 = np.random.default_rng(9); top, top_lab = [], []; seen = set()
    for t_i in rr2.permutation(len(off_tiles)):
        k_, col_, q_ = off_tiles[int(t_i)]; fl_ = groups.get(pathlib.Path(k_).stem)
        if fl_ in seen: continue   # 不同航次各一片（同一航次常是同一片板子的不同視角）
        seen.add(fl_); top.append(cv2.resize(crop(col_, q_), (224, 224))); top_lab.append(f'官方真熱點 {fl_}（2f 段 0 成像）')
        if len(top) == 3: break
    for k in rr2.choice(len(keys), 3, replace=False):
        kk = keys[k]; o = boxes[kk][int(rr2.integers(len(boxes[kk])))]; im = cv2.imread(str(TEST/kk), cv2.IMREAD_COLOR)
        top.append(cv2.resize(crop(im, np.asarray(hgc.rect_transform(o['points'], np, cv2)[0], np.float32)), (224, 224))); top_lab.append('測試段 0 真實（隨機）')
    bot, bot_lab, diag, diag_lab = [], [], [], []
    for lab_, nm, nn_ in ((1, '熱點', 4), (0, '正常', 2)):
        cand = [i for i in range(len(rows)) if L[i] == lab_ and surv[f'{int(rows[i]["row"]):05d}.png']['pass']]
        for i in (rr2.choice(cand, min(nn_, len(cand)), replace=False) if cand else []):
            r = rows[int(i)]; qd = np.asarray(hgc.rect_transform(r['quad'], np, cv2)[0], np.float32)
            f_img = crop(final_frame_of(r['frame']), qd); b_img = crop(hgc.colour_frame(frames[r['frame']], lut), qd)
            bot.append(cv2.resize(f_img, (224, 224))); bot_lab.append(f'最終合成：{nm}（隨機）')
            diag.append(np.hstack([cv2.resize(b_img, (224, 224)), cv2.resize(f_img, (224, 224))])); diag_lab.append(f'{nm}：左 直接套色盤　右 GAN 後')

    def labelled(tiles, labs, head):
        tw = sum(t.shape[1] for t in tiles) if tiles else 224
        sheet = np.vstack([np.full((34, tw, 3), 255, np.uint8), np.hstack(tiles)]) if tiles else np.zeros((34, 224, 3), np.uint8)
        try:
            from PIL import Image, ImageDraw, ImageFont
            fnt = ImageFont.truetype(str(FONT), 15) if FONT.exists() else ImageFont.load_default(); fh_ = ImageFont.truetype(str(FONT), 20) if FONT.exists() else fnt
            pil = Image.fromarray(sheet[:, :, ::-1].copy()); dr_ = ImageDraw.Draw(pil); dr_.text((6, 5), head, fill=(0, 0, 0), font=fh_)
            w = sheet.shape[1]//max(1, len(labs))
            for i, t in enumerate(labs): dr_.rectangle([i*w, 34, i*w + w - 1, 56], fill=(0, 0, 0)); dr_.text((i*w + 4, 36), t, fill=(255, 255, 255), font=fnt)
            return np.asarray(pil)[:, :, ::-1].copy()
        except Exception as e:
            log('label font fallback', type(e).__name__); return sheet
    wtop = labelled(top, top_lab, '上排真實：左三＝官方訓練集真熱點（用 2f 合成同一套段 0 成像程式畫的，不是測試集）；右三＝測試集段 0 隨機模組')
    wbot = labelled(bot, bot_lab, '下排：最終合成（GAN 決定灰階、官方色盤上色，貼回影格的樣子；隨機挑）')
    W = max(wtop.shape[1], wbot.shape[1]); pad = lambda x: np.hstack([x, np.full((x.shape[0], W - x.shape[1], 3), 255, np.uint8)]) if x.shape[1] < W else x
    cv2.imwrite(str(out/'preview_real_vs_final.png'), np.vstack([pad(wtop), np.full((10, W, 3), 255, np.uint8), pad(wbot)]))
    if diag:
        rows_d = [labelled([diag[i]], [diag_lab[i]], '診斷：GAN 前後（除錯用）') for i in range(len(diag))]
        Wd = max(x.shape[1] for x in rows_d); cv2.imwrite(str(out/'diag_before_after.png'), np.vstack([np.hstack([x, np.full((x.shape[0], Wd - x.shape[1], 3), 255, np.uint8)]) for x in rows_d]))
    (out/'DONE').write_text(f'DONE exit=0 gate={m["gate"]}\n', encoding='ascii'); log('DONE', m['gate'])


if __name__ == '__main__': main()
