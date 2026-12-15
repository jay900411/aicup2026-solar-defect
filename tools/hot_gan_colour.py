"""測試 2（12/03 晚定義）：熱點合成圖的彩色 GAN——讓 GAN 直接產生偽彩色訓練圖，官方訓練圖一律不動。
- 起點：經目視核可的 GAN 灰階合成圖（runs/synth_keep/aicup_synth/vlm2f_g1：1,500 對、段 0 尺度、g1 精修過）套 Ironbow 色盤
  （LUT.colorize，正是 Ironbow 反查的反向）；GAN 再把它修成像測試集段 0 真正的偽彩色（缺陷與背景都可以微調）。
- 真實那一側：測試集段 0 偽彩色影格上、v49b 每個模組框拉正的小塊（不讀任何標註）；依影格切 80%／20%，判別器只看 80%。
- 架構與損失同熱點 g1／裂縫 e1（CUT 式 PatchNCE＋多尺度 PatchGAN＋低頻保持），三色、模組小塊 80×128。
- 自動量（不用標註）：KID（DINOv2）與真假小分類器 AUC 的精修前後；熱點對比保留比（熱點列：精修後／精修前的〔查表灰階最大值−中位數〕中位數），
  正常列同樣算。熱點對比保留比 < 0.5（熱點被抹掉大半）→ metrics 記 gate=fail，之後的 VLM 訓練不開（不偷換別的做法）。
輸出（不覆寫）：runs/synth_keep/aicup_synth/hot_gan_colour/<cfg>/{G_ema.pt, metrics.json, refined/<row>.png, preview_real_vs_final.png, diag_before_after.png, DONE}
共用函式（rect_transform／rectify／add_delta／colour_frame）給 VLM 全量訓練組合成圖用。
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
PW, PH = 80, 128
LUT_JSON = ('data/derived/ironbow_lut.json', 'b79119c258cd07478c7a76df2bd3c63ae7f70141b7e0e8b93b0e96ed96ebc765')
GATE_MIN = .5


def need(ok, msg):
    if not ok: raise SystemExit(msg)


def rect_transform(q, np, cv2, pw=PW, ph=PH):
    """四角 → (順時針、短邊在前的四角, 正向, 反向)；依角度排序（y 向下＝順時針），不鏡像。"""
    q = np.asarray(q, np.float32)
    if len(q) == 2: q = np.array([[q[0][0], q[0][1]], [q[1][0], q[0][1]], [q[1][0], q[1][1]], [q[0][0], q[1][1]]], np.float32)
    if len(q) != 4: q = cv2.boxPoints(cv2.minAreaRect(q)).astype(np.float32)
    c = q.mean(0); o = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    if np.linalg.norm(o[1] - o[0]) > np.linalg.norm(o[2] - o[1]): o = np.roll(o, -1, axis=0)
    dst = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], np.float32)
    return o, cv2.getPerspectiveTransform(o, dst), cv2.getPerspectiveTransform(dst, o)


def rectify(img, q, np, cv2):
    _, m, _ = rect_transform(q, np, cv2)
    return cv2.warpPerspective(img, m, (PW, PH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def add_delta(img, delta, q, np, cv2):
    """小塊座標的改動量（精修後−精修前）轉回 img 並疊上（就地）；只在板子外接框內、板內邊緣內縮 1 px。原圖不重取樣。"""
    o, _, inv = rect_transform(q, np, cv2)
    x0, y0 = np.floor(o.min(0)).astype(int) - 2; x1, y1 = np.ceil(o.max(0)).astype(int) + 3
    x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(img.shape[1], x1), min(img.shape[0], y1)
    t = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64) @ inv
    win = cv2.warpPerspective(delta.astype(np.float32), t, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8); cv2.fillPoly(m, [np.round(o - [x0, y0]).astype(np.int32)], 1)
    m = cv2.erode(m, np.ones((3, 3), np.uint8)).astype(bool)
    sub = img[y0:y1, x0:x1].astype(np.float32); sub[m] += win[m]
    img[y0:y1, x0:x1] = np.clip(np.round(sub), 0, 255).astype(np.uint8)
    return img


def colour_frame(gray, lut):
    return lut.colorize(gray, jpeg_quality=95, sampling='444', chroma_down=4)


def gan_frame(gray, rows, refined_dir, lut, np, cv2):
    """合成影格的最終彩色版：套色盤 → 同影格每一列疊上 GAN 改動量（refined/<row>.png − 套色盤後拉正的小塊）。"""
    base = colour_frame(gray, lut); out = base.copy()
    for r in rows:
        ref = cv2.imread(str(pathlib.Path(refined_dir)/f'{int(r["row"]):05d}.png'), cv2.IMREAD_COLOR)
        if ref is None: raise FileNotFoundError(f'refined patch for row {r["row"]}')
        add_delta(out, ref.astype(np.int16) - rectify(base, r['quad'], np, cv2).astype(np.int16), r['quad'], np, cv2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True); ap.add_argument('--boxes', required=True); ap.add_argument('--boxes-sha256', required=True)
    ap.add_argument('--segments', required=True, help='docs/ops/test_segments.json（取段 0 影格）')
    ap.add_argument('--synth', default='runs/synth_keep/aicup_synth/vlm2f_g1')
    ap.add_argument('--ngf', type=int, default=64); ap.add_argument('--nb', type=int, default=9)
    ap.add_argument('--lam-nce', type=float, default=1.0); ap.add_argument('--lam-low', type=float, default=5.0)
    ap.add_argument('--iters', type=int, default=10000); ap.add_argument('--bs', type=int, default=32); ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--cpu-check', action='store_true')
    ap.add_argument('--load-g', default='', help='相對 SP_ROOT 的 G_ema.pt：載入後跳過訓練，只做精修、評估、預覽')
    ap.add_argument('--eval-bs', type=int, default=64)
    a = ap.parse_args()
    out = (ROOT/'cache/tmp'/f'hotgan_cpucheck_{a.cfg}') if a.cpu_check else A/'hot_gan_colour'/a.cfg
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
    from spkit.data.ironbow import IronbowLUT
    lut = IronbowLUT.load(str(ROOT/LUT_JSON[0]), fast=True)
    out.mkdir(parents=True); log_f = open(out/'train.log', 'a', encoding='utf-8')

    def log(*s):
        m = time.strftime('%H:%M:%S') + ' ' + ' '.join(str(x) for x in s); print(m, file=log_f, flush=True); print(m, flush=True)

    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = 'cpu' if a.cpu_check else 'cuda'; cuda = dev == 'cuda'
    rows = json.loads((sd/'manifest.json').read_bytes())['rows']
    if a.cpu_check: rows = [r for r in rows if r['pair'] < 12]; a.bs = 2
    by_frame = {}
    for r in rows: by_frame.setdefault(r['frame'], []).append(r)
    base_c = {}; inp = []
    for f, rs in by_frame.items():
        g = cv2.imread(str(sd/f), cv2.IMREAD_GRAYSCALE); need(g is not None, 'unreadable ' + f); base_c[f] = colour_frame(g, lut)
    for r in rows: inp.append(rectify(base_c[r['frame']], r['quad'], np, cv2))
    inp = np.stack(inp); is_hot = np.array([r['label'] == 'hotspot' for r in rows]); S = torch.from_numpy(inp).to(dev)
    seg0 = {f for s in json.loads(pathlib.Path(a.segments).read_bytes()) if s['seg'] == 0 for f in s['frames']}
    boxes = json.loads(braw); keys = sorted(k for k in boxes if '/IR/' in k and pathlib.Path(k).stem in seg0)
    if a.cpu_check: keys = keys[:6]
    rng = np.random.default_rng(12345); hold = set(rng.choice(keys, size=max(1, len(keys)//5), replace=False).tolist()); tr_l, ho_l = [], []
    for k in keys:
        img = cv2.imread(str(TEST/k), cv2.IMREAD_COLOR); need(img is not None and not (img[..., 0] == img[..., 1]).all(), 'not a colour seg0 frame ' + k)
        for o in boxes[k]: (ho_l if k in hold else tr_l).append(rectify(img, o['points'], np, cv2))
    RT = torch.from_numpy(np.stack(tr_l)).to(dev); ho = np.stack(ho_l)
    RH = torch.from_numpy(ho[np.sort(rng.choice(len(ho), min(len(ho), 4000), replace=False))]).to(dev)
    log('sim', tuple(S.shape), 'hot', int(is_hot.sum()), 'real train', tuple(RT.shape), 'real holdout', tuple(RH.shape), 'seg0 frames', len(keys))

    def to_t(u8): return (u8.float()/127.5 - 1.0).permute(0, 3, 1, 2)
    def to_u8(t): return ((t.permute(0, 2, 3, 1) + 1)*127.5).round().clamp(0, 255).to(torch.uint8)
    def black(u8): return (u8 <= 8).all(-1).unsqueeze(1)

    class Res(nn.Module):
        def __init__(s, c):
            super().__init__(); s.b = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c, affine=True), nn.ReLU(True),
                                                    nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c, affine=True))
        def forward(s, x): return x + s.b(x)

    class Gen(nn.Module):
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
        def forward(s, x):
            h, _ = s.feats(x); return (x + torch.tanh(s.dec(h))).clamp(-1, 1)

    def d_net(ndf=64, nl=3):
        L = [SN(nn.Conv2d(3, ndf, 4, 2, 1)), nn.LeakyReLU(.2, True)]; c = ndf
        for _ in range(1, nl): L += [SN(nn.Conv2d(c, min(c*2, 512), 4, 2, 1)), nn.LeakyReLU(.2, True)]; c = min(c*2, 512)
        return nn.Sequential(*L, SN(nn.Conv2d(c, c, 3, 1, 1)), nn.LeakyReLU(.2, True), SN(nn.Conv2d(c, 1, 3, 1, 1)))

    class MSD(nn.Module):
        def __init__(s): super().__init__(); s.d1 = d_net(); s.d2 = d_net()
        def forward(s, x): return [s.d1(x), s.d2(F.avg_pool2d(x, 2))]

    class Head(nn.Module):
        def __init__(s, c, d=256): super().__init__(); s.m = nn.Sequential(nn.Linear(c, d), nn.ReLU(True), nn.Linear(d, d))
        def forward(s, x): return F.normalize(s.m(x), dim=1)

    G = Gen(a.ngf, a.nb).to(dev); D = MSD().to(dev)
    with torch.no_grad(): _, fs0 = G.feats(torch.zeros(1, 3, PH, PW, device=dev))
    H = nn.ModuleList([Head(f.shape[1]) for f in fs0]).to(dev)
    G_ema = Gen(a.ngf, a.nb).to(dev); G_ema.load_state_dict(G.state_dict()); G_ema.eval()
    loaded_sha = None
    if a.load_g:
        gp = ROOT/a.load_g; need(gp.is_file(), 'no weights: ' + str(gp)); loaded_sha = hashlib.sha256(gp.read_bytes()).hexdigest()
        G_ema.load_state_dict(torch.load(gp, map_location=dev)); log('loaded G_ema', a.load_g, loaded_sha[:16])
    for p in G_ema.parameters(): p.requires_grad_(False)
    optG = torch.optim.Adam(list(G.parameters()) + list(H.parameters()), lr=a.lr, betas=(.5, .999)); optD = torch.optim.Adam(D.parameters(), lr=a.lr, betas=(.5, .999))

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

    def refine(Gm, u8, bs=None):
        res = []; bs = bs or a.eval_bs
        with torch.no_grad():
            for i in range(0, len(u8), bs):
                b = u8[i:i+bs]; x = to_t(b); res.append(to_u8(torch.where(black(b), x, Gm(x))))
        return torch.cat(res)

    peak = (lambda: torch.cuda.max_memory_allocated()/2**30) if cuda else (lambda: 0.)
    iters = 0 if a.load_g else (2 if a.cpu_check else a.iters); t0 = time.time()
    if cuda: torch.cuda.reset_peak_memory_stats()
    for it in range(1, iters + 1):
        lr = a.lr*(1. if it < iters//2 else max(0., 2*(1 - it/iters)))
        for o in (optG, optD):
            for g_ in o.param_groups: g_['lr'] = lr
        xs_u8 = S[torch.randint(0, S.shape[0], (a.bs,), device=dev)]; xr_u8 = RT[torch.randint(0, RT.shape[0], (a.bs,), device=dev)]
        xs, xr = to_t(xs_u8), to_t(xr_u8)
        hs, fx = G.feats(xs); ys = torch.where(black(xs_u8), xs, (xs + torch.tanh(G.dec(hs))).clamp(-1, 1))
        dl = sum(F.relu(1 - o_).mean() for o_ in D(xr)) + sum(F.relu(1 + o_).mean() for o_ in D(ys.detach()))
        optD.zero_grad(set_to_none=True); dl.backward(); optD.step()
        adv = -sum(o_.mean() for o_ in D(ys)); _, fy = G.feats(ys); nce = patch_nce(fx, fy)
        hr, fxr = G.feats(xr); yr = torch.where(black(xr_u8), xr, (xr + torch.tanh(G.dec(hr))).clamp(-1, 1)); _, fyr = G.feats(yr); nce_id = patch_nce(fxr, fyr)
        low = (blur(ys) - blur(xs)).abs().mean(); gl = adv + a.lam_nce*(nce + nce_id) + a.lam_low*low
        optG.zero_grad(set_to_none=True); gl.backward(); optG.step()
        with torch.no_grad():
            dcy = .999 if it > 1000 else 0.
            for pe, pg in zip(G_ema.parameters(), G.parameters()): pe.mul_(dcy).add_(pg.detach(), alpha=1 - dcy)
            for be, bg in zip(G_ema.buffers(), G.buffers()): be.copy_(bg)
        if it % 200 == 0 or it == 1:
            log(f'it {it} D {dl.item():.3f} adv {adv.item():.3f} nce {nce.item():.3f} nce_id {nce_id.item():.3f} low {low.item():.4f} lr {lr:.2e} '
                f'{(time.time() - t0)/it:.3f}s/it peak_GiB {peak():.2f}')
    torch.save(G_ema.state_dict(), out/'G_ema.pt'); log('train done', round(time.time() - t0, 1), 's')
    if cuda:
        del optG, optD, D, H; torch.cuda.empty_cache(); log('after train: reserved_GiB', round(torch.cuda.memory_reserved()/2**30, 2))

    ref = refine(G_ema, S).cpu().numpy(); (out/'refined').mkdir()
    for r, x in zip(rows, ref): need(cv2.imwrite(str(out/'refined'/f'{int(r["row"]):05d}.png'), x), 'png write failed')

    def contrast(u8):  # 查表灰階的（最大值−中位數）
        g = np.stack([lut.to_gray(x) for x in u8]).reshape(len(u8), -1).astype(np.float32); return g.max(1) - np.median(g, 1)
    cb, ca = contrast(inp), contrast(ref)
    ratio = lambda m: float(np.median(ca[m]/np.maximum(cb[m], 1.))) if m.any() else None
    hot_ratio, neg_ratio = ratio(is_hot), ratio(~is_hot)
    import timm
    os.environ['HF_HUB_OFFLINE'] = '1'
    dino = timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True, dynamic_img_size=True).to(dev).eval()
    mean = torch.tensor([.485, .456, .406], device=dev).view(1, 3, 1, 1); std = torch.tensor([.229, .224, .225], device=dev).view(1, 3, 1, 1)

    def dfeat(u8):
        res = []
        with torch.no_grad():
            for i in range(0, len(u8), a.eval_bs):
                t = u8[i:i+a.eval_bs].float().div(255).flip(-1).permute(0, 3, 1, 2); t = F.interpolate(t, size=(224, 140), mode='bilinear', align_corners=False)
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

    n_ev = min(2400, len(inp), len(RH)); ev = np.random.default_rng(7).choice(len(inp), n_ev, replace=False)
    before = torch.from_numpy(inp[ev]).to(dev); after = torch.from_numpy(ref[ev]).to(dev)
    fr, fb, fa = dfeat(RH), dfeat(before), dfeat(after); mk = min(500, len(fr) - 1, len(fb) - 1)
    m = {'cfg': vars(a), 'kid_before': kid(fr, fb, m=mk), 'kid_after': kid(fr, fa, m=mk), 'auc_real_vs_before': auc_rf(RH, before), 'auc_real_vs_after': auc_rf(RH, after),
         'hot_contrast_ratio_median': hot_ratio, 'neg_contrast_ratio_median': neg_ratio, 'gate': 'pass' if (hot_ratio or 0) >= GATE_MIN else 'fail', 'gate_min': GATE_MIN,
         'mean_abs_change': float(np.abs(ref.astype(np.int16) - inp.astype(np.int16)).mean()), 'rows': len(rows), 'peak_GiB': peak(), 'secs': round(time.time() - t0, 1),
         'loaded_g_sha256': loaded_sha}
    (out/'metrics.json').write_text(json.dumps(m, indent=1), encoding='utf-8'); log('metrics', json.dumps(m))

    from vlm_train_ir_aug import crop
    top = []
    hot_keys = [(k, i) for k in sorted(boxes) if '/IR/' in k and pathlib.Path(k).stem in seg0 for i, o in enumerate(boxes[k]) if o['label'] == 'hotspot']
    for j in np.random.default_rng(3).choice(len(hot_keys), min(6, len(hot_keys)), replace=False):
        k, i = hot_keys[j]; im = cv2.imread(str(TEST/k), cv2.IMREAD_COLOR)
        x = cv2.resize(crop(im, np.asarray(boxes[k][i]['points'], np.float32)), (224, 224)); cv2.putText(x, 'REAL seg0 (our hot)', (4, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 2); top.append(x)
    bot, diag = [], []
    for r in [r for r in rows if r['label'] == 'hotspot'][:6]:
        rs = by_frame[r['frame']]; g = cv2.imread(str(sd/r['frame']), cv2.IMREAD_GRAYSCALE)
        fin = crop(gan_frame(g, rs, out/'refined', lut, np, cv2), np.asarray(r['quad'], np.float32)); raw = crop(colour_frame(g, lut), np.asarray(r['quad'], np.float32))
        x = cv2.resize(fin, (224, 224)); cv2.putText(x, 'FINAL SYNTH hot', (4, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 2); bot.append(x)
        diag.append(np.hstack([cv2.resize(raw, (224, 224)), cv2.resize(fin, (224, 224))]))
    while len(top) < len(bot): top.append(np.zeros_like(bot[0]))
    cv2.imwrite(str(out/'preview_real_vs_final.png'), np.vstack([np.hstack(top[:len(bot)]), np.hstack(bot)]))
    cv2.imwrite(str(out/'diag_before_after.png'), np.vstack([np.hstack(diag[i:i+2]) for i in range(0, len(diag) - len(diag) % 2, 2)]))
    (out/'DONE').write_text(f'DONE exit=0 gate={m["gate"]}\n', encoding='ascii'); log('DONE', m['gate'])


if __name__ == '__main__': main()
