"""可見光合成裂縫的對抗式精修，第二版（12/04 不採用 e1：裂縫被抹掉、加了條紋、沒管日夜）。
和第一版（crack_gan_eo.py）的差別，都針對 e1 量到的問題：
- 真實那一側改用抗鋸齒拉正（先 4 倍拉正、再 INTER_AREA 縮回 112×192）：e1 的真實小塊用雙線性直接縮，高頻能量 6.48（抗鋸齒 5.41），
  生成器把合成圖補到 6.43，等於在模仿縮放疊紋。
- 日夜光線用學的：每個合成影格（一對）隨機配一張測試集真實模組當「光線參考」，參考的各色平均與標準差（6 個數）同時給
  生成器（學出來的整體各色縮放＋位移）和判別器（判斷「在這個光線下像不像真的」）。e1 量到真實亮度中位數 166、合成 134、精修後 127。
- 裂縫保護但不鎖死：同一對的畫了的 P 和沒畫的雙胞胎 U 用同一個參考；要求精修後 G(P)−G(U) 與 P−U 在畫痕遮罩內的
  形狀相關 ≥ --keep-corr（0.7）、相對對比（差異大小／板面起伏）≥ --keep-rel（0.8），不足才罰。畫痕區域內判別器的壓力乘 --adv-in-defect（0）。
- 低頻保持只對「調完光線的輸入」、而且放鬆（--lam-low 1）：整體明暗交給光線分支，細部不准亂塗。
- 精修後逐張量裂縫存活（新量法，12/04 在 e1r 驗過能抓到被換成條紋的圓弧與淡掉的白斑）：corr 與 rel 都 ≥ 0.5 才算存活；
  存活表 survival_v2.json 給 VLM 訓練逐張決定用精修圖或原手繪圖。
- 合成影格最終樣子＝整張影格套 P 那一列的光線調整，再疊上各模組的細部修改（final_frame）；預覽畫的就是這個。
e3d（12/04 e3c 目視後再修一次，改動都先定位過）：
- 暗弧變黑塊：最暗那張暗弧 89% 像素 ≤8、格線消失（絕對對比只有 0.74，不是對比被放大）；細部輸出原本硬切在 −1 → 改平滑收斂，
  加死黑懲罰（--lam-dark：板內低於灰階 20 的部分），畫痕區域內細紋理保留（--keep-hf：|HF(G(P))|／|HF(光線調整後的 P)|）。
- 白點 30% 絕對對比被放大超過 1.6 倍 → 絕對對比加上限（--keep-abs-hi）；不加相對對比上限（它的分母是板面起伏，暗光線時本來就變大）。
- 鄰居格線不一致：只有框到的模組有細部修改 → 同一張影格落在 P、N 切片範圍（ctx 2）內的其他模組，也用同一個參考精修並貼回（neighbours.json）。
- 「亮的太少」不改：按每片模組算真實 28%、合成 25%，光線跟參考的相關 0.93（之前的 45% 是每張影格最多抽 6 片的量法）。
- transforms.json、neighbours.json 同時寫進 refined/（VLM 訓練端讀 refined/transforms.json）。
e3f（12/04 不採用 e3e：暗弧不自然、基本弧形畫得不像、邊緣缺少暈邊。判別器的真實樣本改成測試集與訓練集並用）：
- 判別器原本只看測試集模組（多半正常），裂縫區又遮掉，沒有東西教「真的裂縫長怎樣」；加標籤判別器：真實＝訓練集裂縫依航次對種類
  （G01 白點 34、G04 裂紋 310、G07 暗弧 8 個視角＝同一片板子）＋不含裂縫影格的正常板，每片每色標準化（只看形狀、邊緣與相對深淺，光線交給測試集判別器），
  隨機翻轉；假樣本 P 配同種類、U／N 配正常；裂縫區不遮（--lam-lab）。手繪換第三版（crack_eo_v5：圓形投影陰影、柔和半影）。
e3k（12/04 e3j 目視：板子本身的顏色不自然，原因是 e3j 學出的各色增益綠色最低、再加三色共用的負位移，越暗的像素各色差越被放大 → 板子偏紫灰）：
  光線分支改成各色純增益＝參考模組平均÷輸入平均（--colour-mode match，不學、無位移）→ 板子平均顏色就是配到的那片真實測試集模組，陰影對板子的比例不變、不會變褐也不會加深；細部仍由局部分支學。
e3j（12/04 e3i 試跑：形狀對了、陰影跨板縫且鄰板半弧沒被修掉，但亮來源配暗參考時陰影變深褐——光線分支各色位移不同，暗部紅色最高，
  裂縫區又沒有偽彩色判別器管）：畫痕內對板內其餘的色比要和手繪一致（--chroma-tol）、光線分支 [0,1] 尺度各色位移幾乎相同（--wb-limit，
  偏色只來自各色增益，暗處趨向灰、不翻轉）；逐張存活加色比 ≤0.03。
e3e（12/04 e3d 試跑：暗弧仍近乎全黑；死黑懲罰只占總損失千分之幾、沒作用）：最暗暗弧手繪是板子亮度的 58%，整片照參考調暗到 64% 時，
  弧的絕對深度卻沒跟著縮（絕對對比 0.95）→ 弧相對板子變太暗。改：
- 相對深度雙邊保留（--depth-tol）：畫痕內 (P−U) 平均 ÷ U 板內平均，精修後和手繪差不超過 0.12（陰影跟光線等比例變，物理一致）；逐張存活差 ≤0.25。
- 絕對對比下限隨光線增益縮放：keep_abs × min(1, exp(平均 la))（暗光線下對比本來就該變小）；逐張存活同。
- 細部輸出下限：平滑收斂到灰階約 20（真實模組低於 20 的像素 0.013%）；上限維持硬切在 1（避免和光線分支的平滑收斂疊兩次、亮處變平）。
輸出（不覆寫）：runs/synth_keep/aicup_synth/crack_gan/<cfg>/{G_ema.pt, refined/*.png, transforms.json, survival_v2.json, metrics.json,
  preview_real_vs_final.png（上排訓練集真實裂縫、下排最終合成，亮暗都有，中文標籤）, diag_before_after.png（診斷）, train.log, DONE}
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


def need(ok, msg):
    if not ok: raise SystemExit(msg)


def rect_aa(img, q, cs, np, cv2):
    """抗鋸齒拉正：同 cs.rectify 的四角排序，先拉到 4 倍大小再 INTER_AREA 縮回 PW×PH。"""
    o, _, _ = cs.rect_transform(np.asarray(q, np.float32), np, cv2)
    dst = np.array([[0, 0], [cs.PW*4 - 1, 0], [cs.PW*4 - 1, cs.PH*4 - 1], [0, cs.PH*4 - 1]], np.float32)
    big = cv2.warpPerspective(img, cv2.getPerspectiveTransform(o, dst), (cs.PW*4, cs.PH*4), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(big, (cs.PW, cs.PH), interpolation=cv2.INTER_AREA)


def softclip_np(z, np):
    """|z|≤0.8 不變，超過的部分平滑收斂到 ±1（不硬切，陰影與亮部保留層次）；和生成器的 softclip 一模一樣。"""
    a_ = np.abs(z); return np.where(a_ <= 0.8, z, np.sign(z)*(0.8 + 0.2*np.tanh((a_ - 0.8)/0.2)))


def apply_tf(u8, tf, np):
    """整張影像套光線調整（BGR 各色：x'＝x·exp(la)＋b，x 在 [−1,1]）；純黑邊（≤8）不動。"""
    la = np.asarray(tf['la'], np.float32); b = np.asarray(tf['b'], np.float32)
    x = u8.astype(np.float32)/127.5 - 1.0; y = softclip_np(x*np.exp(la) + b, np)
    blk = (u8 <= 8).all(-1, keepdims=True)
    return np.where(blk, u8, np.round((y + 1)*127.5).clip(0, 255).astype(np.uint8))


def final_frame(img, pair_rows, window_of, refined_of, tf_of, cs, np, cv2, extra=()):
    """合成影格的最終樣子：先貼回手繪原生視窗（compose_pair，不加 GAN），整張套「P 那一列」的光線調整，
    再對每一列疊上細部修改＝refined − 該列輸入套自己光線調整後的小塊。refined_of(r)/tf_of(r) 回傳 None 表示該列不用精修。
    extra：同一張影格其他模組（鄰居）的 (四角, 精修小塊, 光線調整)，同法疊上細部修改（e3d）；P 沒過檢查時整張回傳手繪原樣、extra 也不用。"""
    base = cs.compose_pair(img, pair_rows, window_of, None, np, cv2)
    p = [r for r in pair_rows if r['label'] == 'crack']
    tf0 = tf_of(p[0]) if p else None
    if tf0 is None: return base
    out = apply_tf(base, tf0, np)
    items = [(np.asarray(r['quad'], np.float32), refined_of(r), tf_of(r)) for r in pair_rows] + [(np.asarray(q, np.float32), ref, tf) for q, ref, tf in extra]
    for q, ref, tf in items:
        if ref is None or tf is None: continue
        inp = apply_tf(cs.rectify(base, q, np, cv2), tf, np)
        cs.add_delta(out, ref.astype(np.int16) - inp.astype(np.int16), q, np, cv2)
    return out


def quad_iou(q1, q2, np, cv2):
    a1 = abs(cv2.contourArea(np.asarray(q1, np.float32))); a2 = abs(cv2.contourArea(np.asarray(q2, np.float32)))
    inter, _ = cv2.intersectConvexConvex(np.asarray(q1, np.float32), np.asarray(q2, np.float32))
    return float(inter/max(a1 + a2 - inter, 1e-6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True); ap.add_argument('--boxes', required=True); ap.add_argument('--boxes-sha256', required=True)
    ap.add_argument('--synth', default='runs/synth_keep/aicup_synth/crack_eo_v4')
    ap.add_argument('--ngf', type=int, default=64); ap.add_argument('--nb', type=int, default=9)
    ap.add_argument('--lam-nce', type=float, default=1.0); ap.add_argument('--lam-low', type=float, default=2.0)
    ap.add_argument('--lam-keep', type=float, default=5.0); ap.add_argument('--keep-rel', type=float, default=0.8); ap.add_argument('--keep-corr', type=float, default=0.7)
    ap.add_argument('--keep-abs', type=float, default=0.5, help='絕對對比下限：mean|G(P)−G(U)|／mean|P−U|（12/04 試跑：調到很亮時相對對比還在、裂縫卻看不見）')
    ap.add_argument('--adv-in-defect', type=float, default=0.0, help='畫痕區域內判別器壓力的權重（0＝不推生成器去抹裂縫）')
    ap.add_argument('--keep-abs-hi', type=float, default=1.5, help='絕對對比上限（12/04 e3c：白點 30%% 被放大超過 1.6 倍）')
    ap.add_argument('--keep-hf', type=float, default=0.6, help='畫痕區域內細紋理（格線）保留下限：|HF(G(P))|／|HF(光線調整後的 P)|（12/04 e3c：暗弧被壓成沒有格線的死黑）')
    ap.add_argument('--lam-dark', type=float, default=5.0, help='死黑懲罰權重：板內低於灰階 20 的部分（12/04 e3c：最暗暗弧 89%% 像素 ≤8）')
    ap.add_argument('--surv-abs-hi', type=float, default=2.0, help='逐張存活的絕對對比上限')
    ap.add_argument('--depth-tol', type=float, default=0.12, help='相對深度（畫痕內 (P−U) 平均 ÷ U 板內平均）精修後和手繪的容許差（e3e：暗弧相對板子變太暗）')
    ap.add_argument('--surv-depth', type=float, default=0.25, help='逐張存活的相對深度容許差')
    ap.add_argument('--floor-start', type=float, default=-0.78, help='細部輸出下限開始收斂的位置（e3h −0.78＝灰階 28；e3e～e3g 為 −0.64＝灰階 46，疑把真實暗板的暗色壓扁、KID 變差，未驗證）')
    ap.add_argument('--lam-lab', type=float, default=1.0, help='e3f 標籤判別器權重（真實＝訓練集裂縫依種類＋正常板，每片每色標準化；裂縫區也作用）；0＝不用')
    ap.add_argument('--chroma-tol', type=float, default=0.01, help='e3j：畫痕內對板內其餘的色比（各色÷三色和）差，精修後和手繪差的容許值（e3i 暗弧變深褐）；負值＝不用')
    ap.add_argument('--colour-mode', default='match', choices=('match', 'learn'), help='e3k：match＝各色純增益＝參考模組平均÷輸入平均（[0,1] 尺度、無位移）→ 板子平均顏色就是那片真實測試集模組、陰影比例不變；learn＝e3c～e3j 學出的縮放＋位移（e3j 板子偏紫灰、e3i 陰影變褐）')
    ap.add_argument('--wb-limit', action=argparse.BooleanOptionalAction, default=True, help='e3j：光線分支 [0,1] 尺度的各色位移幾乎相同（±0.015）、各色增益差 ±0.12 → 偏色只來自增益、暗處趨向灰，不會亮處藍暗處褐')
    ap.add_argument('--lab-norm', default='joint', choices=('joint', 'perchannel'), help='標籤判別器的標準化：joint（e3i，共用標準差）或 perchannel（e3f～e3h；陰影偏色看不出來，e3f 暗弧變褐紅）')
    ap.add_argument('--label-normals', type=int, default=3000, help='標籤判別器的真實正常板數（訓練集、不含裂縫的影格）')
    ap.add_argument('--no-neighbours', dest='neighbours', action='store_false', help='不精修鄰居模組（e3c 以前的行為）')
    ap.add_argument('--iters', type=int, default=10000); ap.add_argument('--bs', type=int, default=16); ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--real-max', type=int, default=16000)
    ap.add_argument('--smoke', type=int, default=0, help='>0：只跑這麼多步（輸出到 <cfg>_smoke）')
    ap.add_argument('--cpu-check', action='store_true'); ap.add_argument('--eval-bs', type=int, default=64)
    ap.add_argument('--load-g', default='', help='相對 SP_ROOT 的 G_ema.pt：載入後跳過訓練，只做精修、評估、預覽')
    a = ap.parse_args()
    out = (ROOT/'cache/tmp'/f'crackgan2_cpucheck_{a.cfg}') if a.cpu_check else A/'crack_gan'/(a.cfg + ('_smoke' if a.smoke else ''))
    need(not out.exists(), 'exists: ' + str(out))
    sd = (ROOT/a.synth).resolve(); need((sd/'DONE').is_file() and (sd/'manifest.json').is_file(), 'synthetic set incomplete')
    braw = pathlib.Path(a.boxes).read_bytes(); need(hashlib.sha256(braw).hexdigest() == a.boxes_sha256, 'boxes file hash mismatch')
    sys.path.insert(0, str(ROOT/'code_releases/vlmhn-5bd76ec/src')); sys.path.insert(0, str(ROOT/'envs/vlm_adapter_libs_0171')); sys.path.insert(0, str(HERE))
    import cv2
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.utils import spectral_norm as SN
    import crack_synth_eo as cs
    out.mkdir(parents=True); log_f = open(out/'train.log', 'a', encoding='utf-8')

    def log(*s):
        m = time.strftime('%H:%M:%S') + ' ' + ' '.join(str(x) for x in s); print(m, file=log_f, flush=True); print(m, flush=True)

    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = 'cpu' if a.cpu_check else 'cuda'; cuda = dev == 'cuda'
    man = json.loads((sd/'manifest.json').read_bytes()); rows = man['rows']; need(man['patch_wh'] == [cs.PW, cs.PH], 'patch size differs')
    if a.cpu_check:
        keep_pairs = sorted({r['pair'] for r in rows})[:12]; rows = [r for r in rows if r['pair'] in keep_pairs]; a.bs = 6; a.real_max = 64
    pos = [r for r in rows if r['label'] == 'crack']; neg = [r for r in rows if r['label'] != 'crack']
    rd = lambda rel, flag=cv2.IMREAD_COLOR: cv2.imread(str(sd/rel), flag)
    P = np.stack([rd(r['patch']) for r in pos]); U = np.stack([rd(r['twin']) for r in pos]); N = np.stack([rd(r['patch']) for r in neg])
    M = np.stack([rd(r['mask'], cv2.IMREAD_GRAYSCALE) > 0 for r in pos]); kinds = np.array([r['kind'] for r in pos])
    pair_of_pos = np.array([r['pair'] for r in pos]); pair_of_neg = np.array([r['pair'] for r in neg])
    boxes = json.loads(braw); keys = sorted(k for k in boxes if '/EO/' in k)
    if a.cpu_check: keys = keys[:6]
    rng = np.random.default_rng(12345); hold = set(rng.choice(keys, size=max(1, len(keys)//5), replace=False).tolist())
    tr_l, ho_l = [], []
    for k in keys:
        img = cv2.imread(str(TEST/k), cv2.IMREAD_COLOR); need(img is not None, 'unreadable ' + k)
        for o in boxes[k]: (ho_l if k in hold else tr_l).append(rect_aa(img, o['points'], cs, np, cv2))
    tr_l = np.stack(tr_l); ho_l = np.stack(ho_l)
    if len(tr_l) > a.real_max: tr_l = tr_l[np.sort(rng.choice(len(tr_l), a.real_max, replace=False))]
    T = lambda arr: torch.from_numpy(arr).to(dev)
    St_P, St_U, St_N, St_M = T(P), T(U), T(N), T(M)
    RT = T(tr_l); RH = T(ho_l[np.sort(rng.choice(len(ho_l), min(len(ho_l), 4000), replace=False))])
    # ---- e3f：訓練集真實裂縫（依航次對種類：G01 白點、G04 裂紋、G07 暗弧）＋正常板，給標籤判別器（12/04 起判別器的真實樣本除了測試集，也加入訓練集）----
    KMAP = {'G01': 1, 'G04': 2, 'G07': 3}; KIND_ID = {'spot': 1, 'break': 2, 'arc': 3}
    LR = np.zeros((0, cs.PH, cs.PW, 3), np.uint8); LK = np.zeros(0, np.int64)
    if a.lam_lab > 0:
        from spkit.data.labelme import load_train_gt as _ltg
        from spkit.data.splits import load_groups as _lg
        trL = ROOT/'data/train/9_16_train_set/train'; gtL = _ltg(str(trL), modalities=('EO',)); grL = _lg(str(ROOT/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
        items = [(k, j, KMAP[grL.get(pathlib.Path(k).stem)]) for k, v in sorted(gtL.items()) for j, o in enumerate(v)
                 if o['label'] == 'crack' and len(o['points']) >= 2 and grL.get(pathlib.Path(k).stem) in KMAP]
        nrm = [(k, j, 0) for k, v in sorted(gtL.items()) if not any(o['label'] == 'crack' for o in v) for j, o in enumerate(v) if o['label'] == 'solar_panel' and len(o['points']) >= 2]
        if a.cpu_check: items = [it for kk in (1, 2, 3) for it in [x for x in items if x[2] == kk][:4]]; a.label_normals = 24
        nrm = [nrm[i] for i in sorted(rng.choice(len(nrm), min(len(nrm), a.label_normals), replace=False))]
        byf = {}
        for k, j, lab in items + nrm: byf.setdefault(k, []).append((j, lab))
        lr_, lk_ = [], []
        for k in sorted(byf):
            im = cv2.imread(str(trL/'EO/image'/pathlib.Path(k).name), cv2.IMREAD_COLOR); need(im is not None, 'unreadable ' + k)
            for j, lab in byf[k]: lr_.append(rect_aa(im, cs.quad_of(gtL[k][j], np, cv2), cs, np, cv2)); lk_.append(lab)
        LR = np.stack(lr_); LK = np.array(lk_, np.int64)
    log('label D real (train EO):', {n: int((LK == i).sum()) for n, i in (('normal', 0), ('spot', 1), ('break', 2), ('arc', 3))}, 'lam_lab', a.lam_lab)
    log('pos', len(pos), 'neg', len(neg), 'real train', tuple(RT.shape), 'real holdout', tuple(RH.shape), 'frames', len(keys), 'real rectify: 4x + INTER_AREA')

    def to_t(u8): return (u8.float()/127.5 - 1.0).permute(0, 3, 1, 2)
    def to_u8(t): return ((t.permute(0, 2, 3, 1) + 1)*127.5).round().clamp(0, 255).to(torch.uint8)
    def black(u8): return (u8 <= 8).all(-1).unsqueeze(1)
    def gray(t): return t.mean(1, keepdim=True)

    def stats(x, blk):
        w = (~blk).float(); n = w.sum((2, 3)).clamp_min(1.)
        mu = (x*w).sum((2, 3))/n; var = (((x - mu[:, :, None, None])**2)*w).sum((2, 3))/n
        return torch.cat([mu, var.clamp_min(1e-6).sqrt()], 1)

    class Res(nn.Module):
        def __init__(s, c):
            super().__init__(); s.b = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c, affine=True), nn.ReLU(True),
                                                    nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c, affine=True))
        def forward(s, x): return x + s.b(x)

    class Local(nn.Module):
        def __init__(s, ngf, nb):
            super().__init__()
            s.e0 = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(3, ngf, 7), nn.InstanceNorm2d(ngf, affine=True), nn.ReLU(True))
            s.e1 = nn.Sequential(nn.Conv2d(ngf, ngf*2, 3, 2, 1), nn.InstanceNorm2d(ngf*2, affine=True), nn.ReLU(True))
            s.e2 = nn.Sequential(nn.Conv2d(ngf*2, ngf*4, 3, 2, 1), nn.InstanceNorm2d(ngf*4, affine=True), nn.ReLU(True))
            s.res = nn.ModuleList([Res(ngf*4) for _ in range(nb)]); s.nb = nb
            s.dec = nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'), nn.ReflectionPad2d(1), nn.Conv2d(ngf*4, ngf*2, 3), nn.InstanceNorm2d(ngf*2, affine=True), nn.ReLU(True),
                                  nn.Upsample(scale_factor=2, mode='nearest'), nn.ReflectionPad2d(1), nn.Conv2d(ngf*2, ngf, 3), nn.InstanceNorm2d(ngf, affine=True), nn.ReLU(True),
                                  nn.ReflectionPad2d(3), nn.Conv2d(ngf, 3, 7))
        def feats(s, x):
            f0 = s.e0(x); f1 = s.e1(f0); h = s.e2(f1); fs = [f0, f1, h]
            for i, m in enumerate(s.res):
                h = m(h)
                if i in (s.nb//2, s.nb - 1): fs.append(h)
            return h, fs

    def sclip(z):
        """|z|≤0.8 不變，超過的部分平滑收斂到 ±1（不硬切）；和 softclip_np 一模一樣。"""
        az = z.abs(); return torch.where(az <= 0.8, z, z.sign()*(0.8 + 0.2*torch.tanh((az - 0.8)/0.2)))

    class Colour(nn.Module):
        """光線分支：由參考的 6 個數與輸入自己的 6 個數，學出各色縮放 exp(la) 與位移 b（初始為不變）。"""
        def __init__(s):
            super().__init__(); s.m = nn.Sequential(nn.Linear(12, 64), nn.ReLU(True), nn.Linear(64, 64), nn.ReLU(True), nn.Linear(64, 6))
            nn.init.zeros_(s.m[-1].weight); nn.init.zeros_(s.m[-1].bias)
        def forward(s, x, blk, sref):
            if a.colour_mode == 'match':   # e3k：各色純增益對齊參考模組的平均顏色（不學、無位移）
                t_s = (stats(x, blk)[:, :3] + 1)/2; t_r = (sref[:, :3] + 1)/2; g = (t_r/t_s.clamp_min(0.02)).clamp(0.2466, 4.0552)
                la = g.log(); b = g - 1.; y = sclip(x*g[:, :, None, None] + b[:, :, None, None]); return torch.where(blk, x, y), la, b
            o = s.m(torch.cat([sref, stats(x, blk)], 1)); la = o[:, :3].clamp(-1.4, 1.4); b = o[:, 3:].clamp(-1.5, 1.5)
            if a.wb_limit:
                # e3j：[0,1] 尺度下各色位移＝(1−exp(la)+b)/2；各色增益不同時位移跟著不同，色相隨亮度翻轉（e3i：亮處偏藍灰、暗弧變深褐）。
                # 改成位移幾乎三色相同（只容許 ±0.015，約 ±4 灰階）→ 偏色只來自各色增益（亮處偏色、暗處趨向灰），不會翻轉；增益差另限 ±0.12。
                lm = la.mean(1, keepdim=True); la = lm + 0.12*torch.tanh((la - lm)/0.12); g = la.exp()
                k = b - g; km = k.mean(1, keepdim=True); b = km + 0.03*torch.tanh((k - km)/0.03) + g
            y = sclip(x*la.exp()[:, :, None, None] + b[:, :, None, None])   # 平滑收斂，不硬切（12/04 試跑暗弧被壓成死黑）
            return torch.where(blk, x, y), la, b

    def floor_clip(z):
        """細部輸出（e3e）：上限硬切在 1；下限從 −0.64（灰階 46）起平滑收斂到 −0.84（灰階約 20），不會出現死黑。"""
        if a.floor_start <= -0.78: return torch.where(z >= -0.78, z.clamp(max=1.0), -0.78 - 0.06*torch.tanh((-0.78 - z)/0.06))   # e3h：灰階 28 以下才收斂
        return torch.where(z >= -0.64, z.clamp(max=1.0), -0.64 - 0.2*torch.tanh((-0.64 - z)/0.2))

    class Gen(nn.Module):
        def __init__(s, ngf, nb): super().__init__(); s.c = Colour(); s.l = Local(ngf, nb)
        def forward(s, x, blk, sref):
            xc, la, b = s.c(x, blk, sref); h, fs = s.l.feats(xc)
            y = torch.where(blk, x, floor_clip(xc + torch.tanh(s.l.dec(h))))   # e3e：下限灰階約 20（e3c 硬切 −1 → 死黑；e3d 兩邊平滑仍近乎全黑）
            return y, xc, fs, la, b

    def d_net(inc=9, ndf=64, nl=3):
        L = [SN(nn.Conv2d(inc, ndf, 4, 2, 1)), nn.LeakyReLU(.2, True)]; c = ndf
        for _ in range(1, nl): L += [SN(nn.Conv2d(c, min(c*2, 512), 4, 2, 1)), nn.LeakyReLU(.2, True)]; c = min(c*2, 512)
        return nn.Sequential(*L, SN(nn.Conv2d(c, c, 3, 1, 1)), nn.LeakyReLU(.2, True), SN(nn.Conv2d(c, 1, 3, 1, 1)))

    class MSD(nn.Module):
        """條件判別器：影像＋參考光線的 6 個數（攤成 6 個常數通道）。"""
        def __init__(s): super().__init__(); s.d1 = d_net(); s.d2 = d_net()
        def forward(s, x, sref):
            z = torch.cat([x, sref[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])], 1)
            return [s.d1(z), s.d2(F.avg_pool2d(z, 2))]

    class DLab(nn.Module):
        """e3f 標籤判別器：每片每色標準化後的模組＋種類（0 正常、1 白點、2 裂紋、3 暗弧，攤成 4 個常數通道），兩個尺度；裂縫區不遮。"""
        def __init__(s): super().__init__(); s.d1 = d_net(inc=7); s.d2 = d_net(inc=7)
        def forward(s, xn, kind):
            z = torch.cat([xn, F.one_hot(kind, 4).float()[:, :, None, None].expand(-1, -1, xn.shape[2], xn.shape[3])], 1)
            return [s.d1(z), s.d2(F.avg_pool2d(z, 2))]

    def norm3(x, blk):
        """每片模組、每個顏色各自標準化（只算非黑像素）：拿掉光線（整體亮暗與反差），只留形狀、邊緣與相對深淺。"""
        w = (~blk).float(); n = w.sum((2, 3), keepdim=True).clamp_min(1.); mu = (x*w).sum((2, 3), keepdim=True)/n
        sd = ((((x - mu)**2)*w).sum((2, 3), keepdim=True)/n).clamp_min(1e-6).sqrt()
        if a.lab_norm == 'joint': sd = sd.mean(1, keepdim=True)   # e3i：各色只扣自己的平均（去整體白平衡），共用同一個標準差 → 局部偏色（如暗弧變褐紅）看得出來
        return torch.where(blk.expand_as(x), torch.zeros_like(x), ((x - mu)/sd).clamp(-4, 4))

    class Head(nn.Module):
        def __init__(s, c, d=256): super().__init__(); s.m = nn.Sequential(nn.Linear(c, d), nn.ReLU(True), nn.Linear(d, d))
        def forward(s, x): return F.normalize(s.m(x), dim=1)

    G = Gen(a.ngf, a.nb).to(dev); D = MSD().to(dev); DL = DLab().to(dev)
    with torch.no_grad(): _, fs0 = G.l.feats(torch.zeros(1, 3, cs.PH, cs.PW, device=dev))
    H = nn.ModuleList([Head(f.shape[1]) for f in fs0]).to(dev)
    G_ema = Gen(a.ngf, a.nb).to(dev); G_ema.load_state_dict(G.state_dict()); G_ema.eval()
    for p in G_ema.parameters(): p.requires_grad_(False)
    loaded_sha = None
    if a.load_g:
        gp = ROOT/a.load_g; need(gp.is_file(), 'no weights: ' + str(gp)); loaded_sha = hashlib.sha256(gp.read_bytes()).hexdigest()
        G_ema.load_state_dict(torch.load(gp, map_location=dev)); log('loaded G_ema', a.load_g, loaded_sha[:16])
    optG = torch.optim.Adam(list(G.parameters()) + list(H.parameters()), lr=a.lr, betas=(.5, .999)); optD = torch.optim.Adam(list(D.parameters()) + list(DL.parameters()), lr=a.lr, betas=(.5, .999))
    LRt = T(LR); LKt = T(LK); KPt = T(np.array([KIND_ID[k] for k in kinds], np.int64))
    lab_idx = {kk: T(np.where(LK == kk)[0]) for kk in (0, 1, 2, 3)}

    def lab_real(kind_vec):
        """依每個假樣本的種類，抽同種類的訓練集真實模組（隨機左右／上下翻轉）；回傳標準化後的影像。"""
        out = torch.empty((len(kind_vec), cs.PH, cs.PW, 3), dtype=torch.uint8, device=dev)
        for kk in (0, 1, 2, 3):
            sel = (kind_vec == kk).nonzero(as_tuple=True)[0]
            if len(sel) == 0: continue
            pool = lab_idx[kk] if len(lab_idx[kk]) else lab_idx[0]
            out[sel] = LRt[pool[torch.randint(0, len(pool), (len(sel),), device=dev)]]
        x = to_t(out)
        fh = torch.rand(len(x), device=dev) < .5; fv = torch.rand(len(x), device=dev) < .5
        x = torch.where(fh[:, None, None, None], x.flip(3), x); x = torch.where(fv[:, None, None, None], x.flip(2), x)
        return norm3(x, (x <= -1 + 8/127.5).all(1, keepdim=True))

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
        x = F.conv2d(F.pad(x, (6, 6, 0, 0), mode='reflect'), gk.view(1, 1, 1, 13).repeat(3, 1, 1, 1), groups=3)
        return F.conv2d(F.pad(x, (0, 0, 6, 6), mode='reflect'), gk.view(1, 1, 13, 1).repeat(3, 1, 1, 1), groups=3)

    def cell_w(mk, hw):
        """判別器輸出格的權重：格子（含相鄰一格）碰到畫痕就乘 adv_in_defect。"""
        c = F.max_pool2d(F.adaptive_max_pool2d(mk, hw), 3, 1, 1)
        return 1. - (1. - a.adv_in_defect)*c

    def wmean(v, w): return (v*w).sum()/w.sum().clamp_min(1.)

    def keep_terms(xp, xu, yp, yu, mk, bu):
        """裂縫保護：遮罩內 (G(P)−G(U)) 對 (P−U) 的形狀相關與相對對比；回傳每一對的 corr、rel。"""
        d0 = gray(xp) - gray(xu); d1 = gray(yp) - gray(yu); w = mk; n = w.sum((1, 2, 3)).clamp_min(1.)
        m0 = (d0*w).sum((1, 2, 3))/n; m1 = (d1*w).sum((1, 2, 3))/n
        c0 = d0 - m0[:, None, None, None]; c1 = d1 - m1[:, None, None, None]
        corr = (c0*c1*w).sum((1, 2, 3))/((c0**2*w).sum((1, 2, 3))*(c1**2*w).sum((1, 2, 3))).clamp_min(1e-10).sqrt()   # 先加極小值再開根號（12/04 試跑在 sqrt(0) 梯度變 NaN）
        wu = (~bu).float()
        def sd(t):
            nn_ = wu.sum((1, 2, 3)).clamp_min(1.); mu = (t*wu).sum((1, 2, 3))/nn_
            return ((((t - mu[:, None, None, None])**2)*wu).sum((1, 2, 3))/nn_).clamp_min(1e-6).sqrt()
        rel = ((d1.abs()*w).sum((1, 2, 3))/n/(sd(gray(yu)) + 1e-3))/((d0.abs()*w).sum((1, 2, 3))/n/(sd(gray(xu)) + 1e-3) + 1e-6)
        absr = (d1.abs()*w).sum((1, 2, 3))/((d0.abs()*w).sum((1, 2, 3)) + 1e-6)
        return corr, rel, absr

    def depth_terms(xp, xu, yp, yu, mk, bu):
        """相對深度：畫痕內 (P−U) 平均 ÷ U 板內平均（灰階 0..255）；回傳手繪 d0 與精修 d1（每一對）。"""
        g = lambda t: (gray(t) + 1)*127.5
        n = mk.sum((1, 2, 3)).clamp_min(1.); wu = (~bu).float(); nu = wu.sum((1, 2, 3)).clamp_min(1.)
        d0 = ((g(xp) - g(xu))*mk).sum((1, 2, 3))/n/((g(xu)*wu).sum((1, 2, 3))/nu + 1.)
        d1 = ((g(yp) - g(yu))*mk).sum((1, 2, 3))/n/((g(yu)*wu).sum((1, 2, 3))/nu + 1.)
        return d0, d1

    def chroma_terms(xp_, yp_, mk, bp_):
        """畫痕內減板內其餘的色比（各色平均÷三色平均和，[0,1] 尺度）：手繪與精修各一個 [B,3]。"""
        inb = (~bp_).float(); rest = inb*(1 - mk)
        def cm(t, w):
            v = (t + 1)/2; m_ = (v*w).sum((2, 3))/w.sum((2, 3)).clamp_min(1.); return m_/(m_.sum(1, keepdim=True) + 1e-4)
        return cm(xp_, mk) - cm(xp_, rest), cm(yp_, mk) - cm(yp_, rest)

    def hf_ratio(xc_, y_, mk):
        """畫痕區域內細紋理（減去模糊後的絕對值，三色平均）保留比例：精修後／光線調整後的輸入。"""
        h0 = (xc_ - blur(xc_)).abs().mean(1, keepdim=True); h1 = (y_ - blur(y_)).abs().mean(1, keepdim=True)
        return (h1*mk).sum((1, 2, 3))/((h0*mk).sum((1, 2, 3)) + 1e-4)

    peak = (lambda: torch.cuda.max_memory_allocated()/2**30) if cuda else (lambda: 0.)
    iters = 0 if a.load_g else (2 if a.cpu_check else (a.smoke or a.iters)); t0 = time.time()
    k = max(1, a.bs//3); kn = a.bs - 2*k; kr = max(1, a.bs//2); skipped = 0
    def finite_step(opt, params, loss):
        """損失或梯度不是有限數就跳過這一步（不更新），回傳是否有更新。"""
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss): return False
        loss.backward(); gn = torch.nn.utils.clip_grad_norm_(params, 1e3)
        if not torch.isfinite(gn): opt.zero_grad(set_to_none=True); return False
        opt.step(); return True
    if cuda: torch.cuda.reset_peak_memory_stats()
    for it in range(1, iters + 1):
        lr = a.lr*(1. if it < iters//2 else max(0., 2*(1 - it/iters)))
        for o in (optG, optD):
            for g_ in o.param_groups: g_['lr'] = lr
        ip = torch.randint(0, St_P.shape[0], (k,), device=dev); ineg = torch.randint(0, St_N.shape[0], (max(1, kn),), device=dev)
        iref = torch.randint(0, RT.shape[0], (k + max(1, kn),), device=dev); ir = torch.randint(0, RT.shape[0], (a.bs,), device=dev)
        up, uu, un = St_P[ip], St_U[ip], St_N[ineg]; xp, xu, xn = to_t(up), to_t(uu), to_t(un); bp, bu, bn = black(up), black(uu), black(un)
        uref = RT[iref]; sref = stats(to_t(uref), black(uref)); s_pair, s_neg = sref[:k], sref[k:]
        mk = St_M[ip].unsqueeze(1).float()
        yp, xcp, fxp, lap, _ = G(xp, bp, s_pair); yu, xcu, fxu, _, _ = G(xu, bu, s_pair); yn, xcn, fxn, _, _ = G(xn, bn, s_neg)
        ur = RT[ir]; xr = to_t(ur); br = black(ur); s_r = stats(xr, br)
        # 判別器
        dr = D(xr, s_r); dfp = D(yp.detach(), s_pair); dfu = D(yu.detach(), s_pair); dfn = D(yn.detach(), s_neg)
        dl = 0.
        for o_r, o_p, o_u, o_n in zip(dr, dfp, dfu, dfn):
            w_p = cell_w(mk, o_p.shape[-2:]); of = torch.cat([o_p, o_u, o_n]); wf = torch.cat([w_p, torch.ones_like(o_u), torch.ones_like(o_n)])
            dl = dl + F.relu(1 - o_r).mean() + wmean(F.relu(1 + of), wf)
        if a.lam_lab > 0:   # e3f 標籤判別器：P 配同種類訓練集真裂縫、U／N 配訓練集正常板；裂縫區不遮
            kf = torch.cat([KPt[ip], torch.zeros(len(yu) + len(yn), dtype=torch.long, device=dev)])
            yf_n = norm3(torch.cat([yp, yu, yn]).detach(), torch.cat([bp, bu, bn])); xl_n = lab_real(kf)
            dll = 0.
            for o_r, o_f in zip(DL(xl_n, kf), DL(yf_n, kf)): dll = dll + F.relu(1 - o_r).mean() + F.relu(1 + o_f).mean()
            dl = dl + a.lam_lab*dll
        okD = finite_step(optD, list(D.parameters()) + list(DL.parameters()), dl)
        # 生成器
        gp_, gu_, gn_ = D(yp, s_pair), D(yu, s_pair), D(yn, s_neg); adv = 0.
        for o_p, o_u, o_n in zip(gp_, gu_, gn_):
            w_p = cell_w(mk, o_p.shape[-2:]); of = torch.cat([o_p, o_u, o_n]); wf = torch.cat([w_p, torch.ones_like(o_u), torch.ones_like(o_n)])
            adv = adv - wmean(of, wf)
        adv_lab = torch.zeros((), device=dev)
        if a.lam_lab > 0:
            adv_lab = -sum(o_.mean() for o_ in DL(norm3(torch.cat([yp, yu, yn]), torch.cat([bp, bu, bn])), kf)); adv = adv + a.lam_lab*adv_lab
        y_all = torch.cat([yp, yu, yn]); xc_all = torch.cat([xcp, xcu, xcn]); fx_all = [torch.cat(t) for t in zip(fxp, fxu, fxn)]
        _, fy_all = G.l.feats(y_all); nce = patch_nce(fx_all, fy_all)
        xr2, br2, s_r2 = xr[:kr], br[:kr], s_r[:kr]
        yr, _, fxr, _, _ = G(xr2, br2, s_r2); _, fyr = G.l.feats(yr); nce_id = patch_nce(fxr, fyr)
        low = (blur(y_all) - blur(xc_all)).abs().mean()
        corr, rel, absr = keep_terms(xp, xu, yp, yu, mk, bu); hfr = hf_ratio(xcp, yp, mk); dep0, dep1 = depth_terms(xp, xu, yp, yu, mk, bu)
        abs_lo = a.keep_abs*lap.mean(1).exp().clamp(max=1.).detach()   # e3e：暗光線下絕對對比下限跟著縮
        chd = torch.zeros((), device=dev)
        if a.chroma_tol >= 0:
            ch0, ch1 = chroma_terms(xp, yp, mk, bp); chd = (ch1 - ch0).abs().max(1).values.mean()
        keep = (F.relu(a.keep_corr - corr).mean() + F.relu(a.keep_rel - rel).mean() + F.relu(abs_lo - absr).mean()
                + F.relu(absr - a.keep_abs_hi).mean() + F.relu(a.keep_hf - hfr).mean() + F.relu((dep1 - dep0).abs() - a.depth_tol).mean()
                + (10.*F.relu((ch1 - ch0).abs() - a.chroma_tol).sum(1).mean() if a.chroma_tol >= 0 else 0.))
        inb = (~torch.cat([bp, bu, bn])).float()
        dark = (F.relu(-0.84 - y_all)*inb).sum()/(inb.sum()*3).clamp_min(1.)   # 灰階 20 ≈ −0.843
        gl = adv + a.lam_nce*(nce + nce_id) + a.lam_low*low + a.lam_keep*keep + a.lam_dark*dark
        okG = finite_step(optG, list(G.parameters()) + list(H.parameters()), gl)
        if not (okD and okG):
            skipped += 1; log(f'it {it} non-finite loss or gradient: skipped (D ok={okD}, G ok={okG}), total skipped {skipped}')
            need(skipped <= 50, 'too many non-finite steps; stopping instead of training on NaN')
        with torch.no_grad():
            need(all(torch.isfinite(p_).all() for p_ in G.parameters()), f'generator weights became non-finite at it {it}')
            dcy = .999 if it > 1000 else 0.
            for pe, pg in zip(G_ema.parameters(), G.parameters()): pe.mul_(dcy).add_(pg.detach(), alpha=1 - dcy)
            for be, bg in zip(G_ema.buffers(), G.buffers()): be.copy_(bg)
        if it % 200 == 0 or it == 1:
            log(f'it {it} D {dl.item():.3f} adv {adv.item():.3f} adv_lab {adv_lab.item():.3f} nce {nce.item():.3f} nce_id {nce_id.item():.3f} low {low.item():.4f} keep {keep.item():.3f} dark {dark.item():.4f} '
                f'corr {corr.mean().item():.2f} rel {rel.mean().item():.2f} abs {absr.mean().item():.2f} hf {hfr.mean().item():.2f} depth |d1-d0| {(dep1 - dep0).abs().mean().item():.3f} chroma {chd.item():.4f} '
                f'lr {lr:.2e} {(time.time() - t0)/it:.3f}s/it peak_GiB {peak():.2f}')
    torch.save(G_ema.state_dict(), out/'G_ema.pt'); log('train done', round(time.time() - t0, 1), 's')
    if cuda:
        del optG, optD, D, DL, H; torch.cuda.empty_cache(); log('after train: reserved_GiB', round(torch.cuda.memory_reserved()/2**30, 2))

    # ---------- 精修：每一對配一張真實參考（固定亂數），P、U、N 同一對用同一個參考 ----------
    pairs = sorted(set(pair_of_pos.tolist()) | set(pair_of_neg.tolist())); rr = np.random.default_rng(2024)
    ref_of_pair = {p: int(rr.integers(0, RT.shape[0])) for p in pairs}

    def refine(u8, pairs_of):
        outs, las, bs_ = [], [], []
        with torch.no_grad():
            for i in range(0, len(u8), a.eval_bs):
                b = T(u8[i:i+a.eval_bs]); x = to_t(b); blk = black(b)
                ref = RT[torch.as_tensor([ref_of_pair[int(p)] for p in pairs_of[i:i+a.eval_bs]], device=dev)]
                y, _, _, la, bb = G_ema(x, blk, stats(to_t(ref), black(ref))); outs.append(to_u8(y).cpu()); las.append(la.cpu()); bs_.append(bb.cpu())
        return torch.cat(outs).numpy(), torch.cat(las).numpy(), torch.cat(bs_).numpy()

    Pr, laP, bP = refine(P, pair_of_pos); Ur, laU, bU = refine(U, pair_of_pos); Nr, laN, bN = refine(N, pair_of_neg)
    need(all(np.isfinite(v).all() for v in (laP, bP, laU, bU, laN, bN)) and float(Pr.mean()) > 1.0, 'refined outputs are non-finite or black; not saving')
    (out/'refined').mkdir(); tfs = {}
    for lst, arr, la, bb, key in ((pos, Pr, laP, bP, 'patch'), (pos, Ur, laU, bU, 'twin'), (neg, Nr, laN, bN, 'patch')):
        for r, x, l_, b_ in zip(lst, arr, la, bb):
            name = pathlib.Path(r[key]).name; need(cv2.imwrite(str(out/'refined'/name), x), 'png write failed')
            tfs[name] = {'la': [float(v) for v in l_], 'b': [float(v) for v in b_], 'ref': ref_of_pair[int(r['pair'])]}
    # 鄰居（e3d）：同一張影格、外接框碰到 P 或 N 的切片範圍（ctx 2，和 VLM 切片同法）的其他模組，用該對的參考精修；
    # 和該對自己的模組重疊（IoU>0.3）的不算。輸入＝手繪影格（compose_pair）上的拉正小塊，和 final_frame 的輸入同法。
    from spkit.data.labelme import load_train_gt
    tr = ROOT/'data/train/9_16_train_set/train'; gt = load_train_gt(str(tr), modalities=('EO',)); by_name = {pathlib.Path(k).name: k for k in gt}
    nbs = {}; n_nb = 0
    def flush(items):
        if not items: return 0
        y8, la_, b_ = refine(np.stack([t[3] for t in items]), np.array([t[0] for t in items]))
        need(np.isfinite(la_).all() and np.isfinite(b_).all(), 'neighbour transforms non-finite')
        for (p_, j, q, _), yy, l_, bv in zip(items, y8, la_, b_):
            name = f'nb_{int(p_):05d}_{int(j):03d}.png'; need(cv2.imwrite(str(out/'refined'/name), yy), 'png write failed')
            tfs[name] = {'la': [float(v) for v in l_], 'b': [float(v) for v in bv], 'ref': ref_of_pair[int(p_)]}
            nbs.setdefault(str(int(p_)), []).append({'obj': int(j), 'quad': np.asarray(q, np.float32).round(2).tolist(), 'name': name})
        return len(items)
    if a.neighbours:
        prow = {}
        for r in rows: prow.setdefault(r['pair'], []).append(r)
        todo = []
        for p_ in pairs:
            pr = prow[p_]; src = by_name[pathlib.Path(pr[0]['source']).name]
            im = cv2.imread(str(tr/'EO/image'/pathlib.Path(src).name), cv2.IMREAD_COLOR); need(im is not None, 'unreadable ' + src)
            wins = {r['row']: cv2.imread(str(sd/r['window_png']), cv2.IMREAD_COLOR) for r in pr if r['label'] == 'crack'}
            base = cs.compose_pair(im, pr, lambda r: wins[r['row']], None, np, cv2)
            own = [np.asarray(r['quad'], np.float32) for r in pr]; ctxw = []
            for q in own:
                x0, y0 = q.min(0); x1, y1 = q.max(0); cx, cy = (x0 + x1)/2, (y0 + y1)/2; s_ = max(x1 - x0, y1 - y0, 8.)*2.0
                ctxw.append((cx - s_/2, cy - s_/2, cx + s_/2, cy + s_/2))
            for j, o in enumerate(gt[src]):
                if len(o['points']) < 2: continue
                q = cs.quad_of(o, np, cv2); bx0, by0 = q.min(0); bx1, by1 = q.max(0)
                if not any(bx1 > u0 and bx0 < u1 and by1 > v0 and by0 < v1 for u0, v0, u1, v1 in ctxw): continue
                if any(quad_iou(q, oq, np, cv2) > 0.3 for oq in own): continue
                todo.append((p_, j, q, cs.rectify(base, q, np, cv2)))
            if len(todo) >= 512: n_nb += flush(todo); todo = []
        n_nb += flush(todo)
    for d_ in (out, out/'refined'):
        (d_/'transforms.json').write_text(json.dumps(tfs), encoding='utf-8'); (d_/'neighbours.json').write_text(json.dumps(nbs), encoding='utf-8')
    log('neighbours refined', n_nb, 'pairs with neighbours', len(nbs), 'of', len(pairs))

    # ---------- 裂縫存活（新量法）與評估 ----------
    def g_(x): return x.astype(np.float32).mean(-1)
    def hf_np(g): return np.abs(g - cv2.GaussianBlur(g, (13, 13), 2.0, borderType=cv2.BORDER_REFLECT))
    surv = {}; rows_s = []
    for i, r in enumerate(pos):
        mm = M[i]; d0 = (g_(P[i]) - g_(U[i]))[mm]; d1 = (g_(Pr[i]) - g_(Ur[i]))[mm]
        c = float(np.corrcoef(d0, d1)[0, 1]) if d0.std() > 1e-6 and d1.std() > 1e-6 else 0.0
        rl = float((np.abs(d1).mean()/(g_(Ur[i]).std() + 1e-6))/(np.abs(d0).mean()/(g_(U[i]).std() + 1e-6) + 1e-9))
        ab = float(np.abs(d1).mean()/(np.abs(d0).mean() + 1e-9))
        tf_i = tfs[pathlib.Path(r['patch']).name]; xc_np = apply_tf(P[i], tf_i, np)
        hr = float(hf_np(g_(Pr[i]))[mm].mean()/(hf_np(g_(xc_np))[mm].mean() + 1e-6)) if mm.any() else 1.0
        inb = P[i].max(-1) > 8; dk = float(((Pr[i].max(-1) <= 8) & inb).sum()/max(1, int(inb.sum())))
        ub = U[i].max(-1) > 8
        dp0 = float((g_(P[i]) - g_(U[i]))[mm].mean()/(g_(U[i])[ub].mean() + 1.)) if mm.any() else 0.0
        dp1 = float((g_(Pr[i]) - g_(Ur[i]))[mm].mean()/(g_(Ur[i])[ub].mean() + 1.)) if mm.any() else 0.0
        gain = min(1.0, float(np.exp(np.mean(tf_i['la']))))
        rest_m = inb & ~mm
        def cm_np(img, w):
            v_ = img.astype(np.float64)[w].mean(0) if w.any() else np.ones(3); return v_/(v_.sum() + 1e-6)
        chg = float(np.abs((cm_np(Pr[i], mm) - cm_np(Pr[i], rest_m)) - (cm_np(P[i], mm) - cm_np(P[i], rest_m))).max()) if mm.any() else 0.0
        ok = bool(c >= .5 and rl >= .5 and ab >= .4*gain and ab <= a.surv_abs_hi and hr >= .4 and dk <= .05 and abs(dp1 - dp0) <= a.surv_depth and (a.chroma_tol < 0 or chg <= .03))
        surv[pathlib.Path(r['patch']).name] = {'kind': r['kind'], 'corr': c, 'rel': rl, 'abs': ab, 'hf': hr, 'dead_black': dk, 'depth_hand': dp0, 'depth_refined': dp1,
                                               'gain': gain, 'chroma_shift': chg, 'pass': ok}; rows_s.append((r['kind'], c, rl, ab, hr, dk, ok, abs(dp1 - dp0), chg))
    (out/'survival_v2.json').write_text(json.dumps(surv), encoding='utf-8')
    by_kind = {}
    for kd in sorted(set(kinds)):
        sel = [x for x in rows_s if x[0] == kd]; col_ = lambda k_: np.array([x[k_] for x in sel])
        by_kind[kd] = dict(n=len(sel), corr_median=float(np.median(col_(1))), rel_median=float(np.median(col_(2))), abs_median=float(np.median(col_(3))),
                           hf_median=float(np.median(col_(4))), dead_black_gt5pct=float(np.mean(col_(5) > .05)), abs_gt_hi=float(np.mean(col_(3) > a.surv_abs_hi)),
                           depth_diff_median=float(np.median(col_(7))), depth_diff_gt_surv=float(np.mean(col_(7) > a.surv_depth)),
                           chroma_shift_median=float(np.median(col_(8))), chroma_shift_gt_003=float(np.mean(col_(8) > .03)), pass_rate=float(np.mean(col_(6))))
    import timm
    os.environ['HF_HUB_OFFLINE'] = '1'
    dino = timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True, dynamic_img_size=True).to(dev).eval()
    mean = torch.tensor([.485, .456, .406], device=dev).view(1, 3, 1, 1); std = torch.tensor([.229, .224, .225], device=dev).view(1, 3, 1, 1)

    def dfeat(u8):
        res = []
        with torch.no_grad():
            for i in range(0, len(u8), a.eval_bs):
                t = u8[i:i+a.eval_bs].float().div(255).flip(-1).permute(0, 3, 1, 2)
                t = F.interpolate(t, size=(224, 126), mode='bilinear', align_corners=False)
                res.append(dino.forward_features((t - mean)/std)[:, 0].float())
        return torch.cat(res).cpu().numpy().astype(np.float64)

    def kid(x, y, n_sub=50, m=500):
        d = x.shape[1]; vals = []; r2 = np.random.default_rng(0)
        for _ in range(n_sub):
            a_ = x[r2.choice(len(x), m, replace=False)]; b_ = y[r2.choice(len(y), m, replace=False)]
            kxx = (a_ @ a_.T/d + 1)**3; kyy = (b_ @ b_.T/d + 1)**3; kxy = (a_ @ b_.T/d + 1)**3
            vals.append((kxx.sum() - np.trace(kxx))/(m*(m - 1)) + (kyy.sum() - np.trace(kyy))/(m*(m - 1)) - 2*kxy.mean())
        return float(np.mean(vals)), float(np.std(vals))

    def auc_rf(realu8, fakeu8, epochs=3):
        X = torch.cat([realu8, fakeu8]); y = torch.cat([torch.ones(len(realu8)), torch.zeros(len(fakeu8))]).to(dev)
        perm = torch.randperm(len(X), device=dev); X, y = X[perm], y[perm]; ntr = int(.8*len(X))
        net = nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 1)).to(dev)
        op = torch.optim.Adam(net.parameters(), 1e-3)
        for _ in range(epochs):
            for i in range(0, ntr, 128):
                l_ = F.binary_cross_entropy_with_logits(net(to_t(X[i:min(i+128, ntr)])).squeeze(1), y[i:min(i+128, ntr)]); op.zero_grad(); l_.backward(); op.step()
        with torch.no_grad(): s = torch.cat([net(to_t(X[i:i+512])).squeeze(1) for i in range(ntr, len(X), 512)]).cpu().numpy()
        t = y[ntr:].cpu().numpy(); o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); npos = t.sum(); nneg = len(t) - npos
        return float((r[t == 1].sum() - npos*(npos + 1)/2)/(npos*nneg)) if npos and nneg else None

    sim = np.concatenate([P, N]); simr = np.concatenate([Pr, Nr])
    n_ev = min(2400, len(sim), len(RH)); ev = np.random.default_rng(7).choice(len(sim), n_ev, replace=False)
    before = T(sim[ev]); after = T(simr[ev]); fr, fb, fa = dfeat(RH), dfeat(before), dfeat(after); mk_ = min(500, len(fr) - 1, len(fb) - 1)
    q = [5, 25, 50, 75, 95]; mg = lambda arr: np.percentile(arr.reshape(len(arr), -1, 3).mean(-1).mean(1), q).round(1).tolist()
    m = {'cfg': vars(a), 'kid_before': kid(fr, fb, m=mk_), 'kid_after': kid(fr, fa, m=mk_), 'auc_real_vs_before': auc_rf(RH, before), 'auc_real_vs_after': auc_rf(RH, after),
         'survival_v2_by_kind': by_kind, 'survival_v2_pass_overall': float(np.mean([v['pass'] for v in surv.values()])),
         'mean_gray_quantiles': {'q': q, 'real_holdout': mg(RH.cpu().numpy()), 'synth_before': mg(sim), 'synth_after': mg(simr)},
         'hf_rowdiff_median': {k_: float(np.median(np.abs(np.diff(v.astype(np.float32).mean(-1), axis=1)).mean((1, 2)))) for k_, v in
                               (('real_holdout', RH.cpu().numpy()[:1000]), ('synth_before', sim[:1000]), ('synth_after', simr[:1000]))},
         'dark_px_le20_share': {k_: float(((v.max(-1) <= 20) & (m_.max(-1) > 8)).sum()/max(1, int((m_.max(-1) > 8).sum()))) for k_, v, m_ in
                                (('real_holdout', RH.cpu().numpy()[:1000], RH.cpu().numpy()[:1000]), ('synth_before', sim[:1000], sim[:1000]), ('synth_after', simr[:1000], sim[:1000]))},
         'neighbours_refined': n_nb, 'pairs_with_neighbours': len(nbs),
         'peak_GiB': peak(), 'secs': round(time.time() - t0, 1), 'boxes_sha256': a.boxes_sha256, 'loaded_g_sha256': loaded_sha}
    (out/'metrics.json').write_text(json.dumps(m, indent=1), encoding='utf-8'); log('metrics', json.dumps(m))

    # ---------- 目視用的兩區圖：上排訓練集真實裂縫、下排最終合成（亮、暗各一），另一張診斷圖 ----------
    from vlm_train_ir_aug import crop
    from spkit.data.labelme import load_train_gt
    from spkit.data.splits import load_groups
    tr = ROOT/'data/train/9_16_train_set/train'; gt = load_train_gt(str(tr), modalities=('EO',))
    groups = load_groups(str(ROOT/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
    byg = {}
    for kk, v in sorted(gt.items()):
        for j, o in enumerate(v):
            if o['label'] == 'crack' and len(o['points']) >= 2: byg.setdefault(groups.get(pathlib.Path(kk).stem), []).append((kk, j))
    rr2 = np.random.default_rng(7); top, top_lab = [], []
    for g, nm in (('G01', '白點'), ('G04', '裂紋'), ('G07', '暗弧')):
        for i in rr2.choice(len(byg[g]), 2, replace=False):
            kk, j = byg[g][i]; im = cv2.imread(str(tr/'EO/image'/pathlib.Path(kk).name), cv2.IMREAD_COLOR)
            top.append(cv2.resize(crop(im, cs.quad_of(gt[kk][j], np, cv2)), (224, 224))); top_lab.append(f'真實訓練集 {g}（{nm}）')
    pidx = {r['row']: i for i, r in enumerate(pos)}; nidx = {r['row']: i for i, r in enumerate(neg)}
    def refined_of(r):
        if r['label'] == 'crack':
            i = pidx[r['row']]; return Pr[i] if surv[pathlib.Path(r['patch']).name]['pass'] else None
        return Nr[nidx[r['row']]]
    def tf_of(r):
        if r['label'] == 'crack' and not surv[pathlib.Path(r['patch']).name]['pass']: return None
        return tfs[pathlib.Path(r['patch']).name]
    bri = {i: float(Pr[i].mean()) for i in range(len(pos))}; bot, bot_lab, diag, diag_lab = [], [], [], []
    names = {'spot': '白點', 'break': '裂紋', 'arc': '暗弧'}
    for kind in ('spot', 'break', 'arc'):
        ok = [i for i, r in enumerate(pos) if r['kind'] == kind and surv[pathlib.Path(r['patch']).name]['pass']]
        if not ok: continue
        ok.sort(key=lambda i: bri[i])
        for i, tag in ((ok[-1], '亮'), (ok[0], '暗')):
            r0 = pos[i]; im = cv2.imread(str(tr/'EO/image'/pathlib.Path(r0['source']).name), cv2.IMREAD_COLOR)
            pr = [r for r in rows if r['pair'] == r0['pair']]; wpng = cv2.imread(str(sd/r0['window_png']), cv2.IMREAD_COLOR)
            ex = [(np.asarray(e['quad'], np.float32), cv2.imread(str(out/'refined'/e['name']), cv2.IMREAD_COLOR), tfs[e['name']]) for e in nbs.get(str(int(r0['pair'])), [])]
            fin = crop(final_frame(im, pr, lambda r: wpng, refined_of, tf_of, cs, np, cv2, extra=ex), np.asarray(r0['quad'], np.float32))
            raw = crop(cs.compose_pair(im, pr, lambda r: wpng, None, np, cv2), np.asarray(r0['quad'], np.float32))
            bot.append(cv2.resize(fin, (224, 224))); bot_lab.append(f'最終合成：{names[kind]}（{tag}）')
            diag.append(np.hstack([cv2.resize(raw, (224, 224)), cv2.resize(fin, (224, 224))])); diag_lab.append(f'{names[kind]}（{tag}）左：只有手繪　右：精修後')

    def labelled(tiles, labs, head):
        tw = sum(t.shape[1] for t in tiles) if tiles else 224
        sheet = np.vstack([np.full((34, tw, 3), 255, np.uint8), np.hstack(tiles)]) if tiles else np.zeros((34, 224, 3), np.uint8)
        try:
            from PIL import Image, ImageDraw, ImageFont
            fnt = ImageFont.truetype(str(FONT), 16) if FONT.exists() else ImageFont.load_default(); fh = ImageFont.truetype(str(FONT), 20) if FONT.exists() else fnt
            pil = Image.fromarray(sheet[:, :, ::-1].copy()); dr_ = ImageDraw.Draw(pil); dr_.text((6, 5), head, fill=(0, 0, 0), font=fh)
            w = sheet.shape[1]//max(1, len(labs))
            for i, t in enumerate(labs):
                dr_.rectangle([i*w, 34, i*w + w - 1, 56], fill=(0, 0, 0)); dr_.text((i*w + 4, 36), t, fill=(255, 255, 255), font=fnt)
            return np.asarray(pil)[:, :, ::-1].copy()
        except Exception as e:
            log('label font fallback', type(e).__name__); return sheet

    wtop = labelled(top, top_lab, '上排：訓練集的真實裂縫'); wbot = labelled(bot, bot_lab, '下排：最終合成（GAN 精修後，貼回影格的樣子）')
    W = max(wtop.shape[1], wbot.shape[1]); pad = lambda x: np.hstack([x, np.full((x.shape[0], W - x.shape[1], 3), 255, np.uint8)]) if x.shape[1] < W else x
    cv2.imwrite(str(out/'preview_real_vs_final.png'), np.vstack([pad(wtop), np.full((10, W, 3), 255, np.uint8), pad(wbot)]))
    if diag:
        rows_d = [labelled([diag[i]], [diag_lab[i]], '診斷：精修前後（除錯用）') for i in range(len(diag))]
        Wd = max(x.shape[1] for x in rows_d); cv2.imwrite(str(out/'diag_before_after.png'), np.vstack([np.hstack([x, np.full((x.shape[0], Wd - x.shape[1], 3), 255, np.uint8)]) for x in rows_d]))
    (out/'DONE').write_text('DONE exit=0\n', encoding='ascii'); log('DONE')


if __name__ == '__main__': main()
