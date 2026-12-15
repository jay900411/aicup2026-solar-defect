# 在 5090 執行（WMI 背景工作，由 gan_refine_deploy.py 部署）：段 0 對抗式精修（CUT 式 PatchNCE＋多尺度 PatchGAN），規格 docs/spec/gan-refiner-seg0.md。
# 輸入：runs/synth_keep/aicup_synth/merged2f_s61（2f 臂的段 0 尺度切片，第 0 通道）；真實＝runs/submit/v5c/crops_ir 段 0 模組切片第 0 通道（不讀任何標註）。
# 段 0 依影格切 80%／20%：判別器只看 80%，20% 留給評估。
# 用法：python gan_refine_2f.py --cfg NAME --ngf 64 --nb 9 --lam-nce 1 --lam-low 5 --iters 30000 [--smoke 200]
# 輸出（不覆寫）：<A>/gan2f/<cfg>/{G_ema.pt, metrics.json, samples.npz, train.log, DONE}
import argparse
import json
import math
import os
import pathlib
import sys
import time
import csv

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm as SN

ap = argparse.ArgumentParser()
ap.add_argument('--cfg', required=True); ap.add_argument('--ngf', type=int, default=64); ap.add_argument('--nb', type=int, default=9)
ap.add_argument('--lam-nce', type=float, default=1.0); ap.add_argument('--lam-low', type=float, default=5.0); ap.add_argument('--iters', type=int, default=30000)
ap.add_argument('--bs', type=int, default=32); ap.add_argument('--lr', type=float, default=2e-4); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--smoke', type=int, default=0, help='>0：只跑這麼多步、評估用小樣本，量速度用')
a = ap.parse_args()
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
OUT = A / 'gan2f' / (a.cfg + ('_smoke' if a.smoke else ''))
if (OUT / 'DONE').exists():
    raise SystemExit('exists: ' + str(OUT))
OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / 'train.log', 'a', encoding='utf-8')


def log(*s):
    m = time.strftime('%H:%M:%S') + ' ' + ' '.join(str(x) for x in s)
    print(m, file=LOG, flush=True)


torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = 'cuda'
SEG0 = set(json.loads(os.environ['SEG0_JSON']) if 'SEG0_JSON' in os.environ else json.loads((pathlib.Path(__file__).parent / 'seg0_frames.json').read_text(encoding='utf-8')))
# ---------- 資料 ----------
sim = np.load(A / 'merged2f_s61' / 'crops_IR.npy', mmap_mode='r')
simrows = list(csv.DictReader(open(A / 'merged2f_s61' / 'manifest_IR.csv', encoding='utf-8')))
S = torch.from_numpy(np.ascontiguousarray(sim[:, 0])).to(dev)  # uint8 [N,128,80]
is_syn = np.array([r['key'].startswith('synth') for r in simrows]); is_hot = np.array([r['label'] == 'hotspot' for r in simrows])
te = ROOT / 'runs' / 'submit' / 'v5c' / 'crops_ir'
real = np.load(te / 'crops_IR.npy', mmap_mode='r')
rr = [r for r in csv.DictReader(open(te / 'manifest_IR.csv', encoding='utf-8')) if pathlib.Path(r['key']).stem in SEG0]
frames = sorted({pathlib.Path(r['key']).stem for r in rr})
rng = np.random.default_rng(12345)
hold = set(rng.choice(frames, size=max(1, len(frames) // 5), replace=False).tolist())
idx_tr = np.array(sorted(int(r['idx']) for r in rr if pathlib.Path(r['key']).stem not in hold))
idx_ho = np.array(sorted(int(r['idx']) for r in rr if pathlib.Path(r['key']).stem in hold))
RT = torch.from_numpy(np.ascontiguousarray(real[idx_tr, 0])).to(dev)
RH = torch.from_numpy(np.ascontiguousarray(real[idx_ho, 0])).to(dev)
log('sim', tuple(S.shape), 'synthetic', int(is_syn.sum()), 'real train', tuple(RT.shape), 'real holdout', tuple(RH.shape), 'holdout frames', len(hold))


def to_t(u8):  # uint8 → [-1,1] float, [B,1,H,W]
    return (u8.float() / 127.5 - 1.0).unsqueeze(1)


def black_mask(u8):
    return (u8 <= 8).unsqueeze(1)


# ---------- 網路 ----------
class ResBlock(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.b = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c, affine=True), nn.ReLU(True),
                            nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c, affine=True))

    def forward(s, x):
        return x + s.b(x)


class Gen(nn.Module):
    def __init__(s, ngf, nb):
        super().__init__()
        s.e0 = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(1, ngf, 7), nn.InstanceNorm2d(ngf, affine=True), nn.ReLU(True))
        s.e1 = nn.Sequential(nn.Conv2d(ngf, ngf * 2, 3, 2, 1), nn.InstanceNorm2d(ngf * 2, affine=True), nn.ReLU(True))
        s.e2 = nn.Sequential(nn.Conv2d(ngf * 2, ngf * 4, 3, 2, 1), nn.InstanceNorm2d(ngf * 4, affine=True), nn.ReLU(True))
        s.res = nn.ModuleList([ResBlock(ngf * 4) for _ in range(nb)])
        # 12/01 改：轉置卷積放大會留下棋盤格紋（煙霧測試看得到），改成「最近鄰放大＋3×3 卷積」（resize-convolution）。
        s.dec = nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'), nn.ReflectionPad2d(1), nn.Conv2d(ngf * 4, ngf * 2, 3), nn.InstanceNorm2d(ngf * 2, affine=True), nn.ReLU(True),
                              nn.Upsample(scale_factor=2, mode='nearest'), nn.ReflectionPad2d(1), nn.Conv2d(ngf * 2, ngf, 3), nn.InstanceNorm2d(ngf, affine=True), nn.ReLU(True),
                              nn.ReflectionPad2d(3), nn.Conv2d(ngf, 1, 7))
        s.nb = nb

    def feats(s, x):
        f0 = s.e0(x); f1 = s.e1(f0); h = s.e2(f1); fs = [f0, f1, h]
        for i, m in enumerate(s.res):
            h = m(h)
            if i in (s.nb // 2, s.nb - 1):
                fs.append(h)
        return h, fs

    def forward(s, x):
        h, _ = s.feats(x)
        return (x + torch.tanh(s.dec(h))).clamp(-1, 1)


def d_net(ndf=64, nl=3):
    L = [SN(nn.Conv2d(1, ndf, 4, 2, 1)), nn.LeakyReLU(0.2, True)]; c = ndf
    for _ in range(1, nl):
        L += [SN(nn.Conv2d(c, min(c * 2, 512), 4, 2, 1)), nn.LeakyReLU(0.2, True)]; c = min(c * 2, 512)
    L += [SN(nn.Conv2d(c, c, 3, 1, 1)), nn.LeakyReLU(0.2, True), SN(nn.Conv2d(c, 1, 3, 1, 1))]
    return nn.Sequential(*L)


class MSD(nn.Module):
    def __init__(s):
        super().__init__(); s.d1 = d_net(); s.d2 = d_net()

    def forward(s, x):
        return [s.d1(x), s.d2(F.avg_pool2d(x, 2))]


class Head(nn.Module):
    def __init__(s, c, d=256):
        super().__init__(); s.m = nn.Sequential(nn.Linear(c, d), nn.ReLU(True), nn.Linear(d, d))

    def forward(s, x):
        return F.normalize(s.m(x), dim=1)


G = Gen(a.ngf, a.nb).to(dev); D = MSD().to(dev)
with torch.no_grad():
    _, fs0 = G.feats(torch.zeros(1, 1, 128, 80, device=dev))
H = nn.ModuleList([Head(f.shape[1]) for f in fs0]).to(dev)
G_ema = Gen(a.ngf, a.nb).to(dev); G_ema.load_state_dict(G.state_dict()); G_ema.eval()
for p in G_ema.parameters():
    p.requires_grad_(False)
optG = torch.optim.Adam(list(G.parameters()) + list(H.parameters()), lr=a.lr, betas=(0.5, 0.999))
optD = torch.optim.Adam(D.parameters(), lr=a.lr, betas=(0.5, 0.999))
log('G params', sum(p.numel() for p in G.parameters()), 'D params', sum(p.numel() for p in D.parameters()))


def patch_nce(fx, fy, n=256, tau=0.07):
    loss = 0.0
    for l, (a_, b_) in enumerate(zip(fx, fy)):
        B_, C_, h_, w_ = a_.shape
        idx = torch.randint(0, h_ * w_, (n,), device=dev)
        qa = a_.flatten(2)[:, :, idx].permute(0, 2, 1).reshape(-1, C_); qb = b_.flatten(2)[:, :, idx].permute(0, 2, 1).reshape(-1, C_)
        za = H[l](qa).detach().view(B_, n, -1); zb = H[l](qb).view(B_, n, -1)  # 同 CUT：鍵那一側在投影後斷開梯度
        logits = torch.bmm(zb, za.transpose(1, 2)) / tau
        loss = loss + F.cross_entropy(logits.reshape(-1, n), torch.arange(n, device=dev).repeat(B_))
    return loss / len(fx)


gk = torch.tensor([math.exp(-(i - 6) ** 2 / (2 * 2.0 ** 2)) for i in range(13)], device=dev); gk = gk / gk.sum()


def blur(x):
    x = F.conv2d(F.pad(x, (6, 6, 0, 0), mode='reflect'), gk.view(1, 1, 1, 13))
    return F.conv2d(F.pad(x, (0, 0, 6, 6), mode='reflect'), gk.view(1, 1, 13, 1))


def refine(Gm, u8, bs=512):
    out = []
    with torch.no_grad():
        for i in range(0, len(u8), bs):
            b = u8[i:i + bs]; x = to_t(b); y = Gm(x)
            y = torch.where(black_mask(b), x, y)
            out.append(((y.squeeze(1) + 1) * 127.5).round().clamp(0, 255).to(torch.uint8))
    return torch.cat(out)


iters = a.smoke if a.smoke else a.iters
t0 = time.time()
for it in range(1, iters + 1):
    lr = a.lr * (1.0 if it < iters // 2 else max(0.0, 2 * (1 - it / iters)))
    for o in (optG, optD):
        for g_ in o.param_groups:
            g_['lr'] = lr
    bi = torch.randint(0, S.shape[0], (a.bs,), device=dev); ri = torch.randint(0, RT.shape[0], (a.bs,), device=dev)
    xs_u8 = S[bi]; xr_u8 = RT[ri]
    xs = to_t(xs_u8); xr = to_t(xr_u8)
    hs, fx = G.feats(xs)  # 重用編碼特徵（輸入那一側的 PatchNCE 鍵）
    ys = (xs + torch.tanh(G.dec(hs))).clamp(-1, 1); ys = torch.where(black_mask(xs_u8), xs, ys)
    # D
    dl = sum(F.relu(1 - o_).mean() for o_ in D(xr)) + sum(F.relu(1 + o_).mean() for o_ in D(ys.detach()))
    optD.zero_grad(set_to_none=True); dl.backward(); optD.step()
    # G
    adv = -sum(o_.mean() for o_ in D(ys))
    _, fy = G.feats(ys)
    nce = patch_nce(fx, fy)
    hr, fxr = G.feats(xr)
    yr = (xr + torch.tanh(G.dec(hr))).clamp(-1, 1); yr = torch.where(black_mask(xr_u8), xr, yr)
    _, fyr = G.feats(yr)
    nce_id = patch_nce(fxr, fyr)
    low = (blur(ys) - blur(xs)).abs().mean()
    gl = adv + a.lam_nce * (nce + nce_id) + a.lam_low * low
    optG.zero_grad(set_to_none=True); gl.backward(); optG.step()
    with torch.no_grad():
        dcy = 0.999 if it > 1000 else 0.0
        for pe, pg in zip(G_ema.parameters(), G.parameters()):
            pe.mul_(dcy).add_(pg.detach(), alpha=1 - dcy)
        for be, bg in zip(G_ema.buffers(), G.buffers()):
            be.copy_(bg)
    if it % 200 == 0 or it == 1:
        log(f'it {it} D {dl.item():.3f} adv {adv.item():.3f} nce {nce.item():.3f} nce_id {nce_id.item():.3f} low {low.item():.4f} lr {lr:.2e} {(time.time() - t0) / it:.3f}s/it')
torch.save(G_ema.state_dict(), OUT / 'G_ema.pt')
log('train done', round(time.time() - t0, 1), 's')

# ---------- 評估（不用任何標註） ----------
rs = np.random.default_rng(7)
n_ev = 1000 if a.smoke else 4000
ev_idx = torch.from_numpy(np.concatenate([rs.choice(np.where(~is_syn)[0], int(n_ev * 0.75), replace=False),
                                          rs.choice(np.where(is_syn)[0], n_ev - int(n_ev * 0.75), replace=False)])).to(dev)
before = S[ev_idx]; after = refine(G_ema, before)
hold_real = RH[torch.from_numpy(rs.choice(RH.shape[0], min(RH.shape[0], n_ev), replace=False)).to(dev)]
import timm  # noqa: E402
os.environ['HF_HUB_OFFLINE'] = '1'
dino = timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True, dynamic_img_size=True).to(dev).eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def dfeat(u8):
    out = []
    with torch.no_grad():
        for i in range(0, len(u8), 256):
            t = u8[i:i + 256].float().div(255).unsqueeze(1).repeat(1, 3, 1, 1)
            t = F.interpolate(t, size=(224, 140), mode='bilinear', align_corners=False)
            out.append(dino.forward_features((t - mean) / std)[:, 0].float())
    return torch.cat(out).cpu().numpy().astype(np.float64)


def kid(x, y, n_sub=50, m=500):
    d = x.shape[1]; vals = []
    r2 = np.random.default_rng(0)
    for _ in range(n_sub):
        a_ = x[r2.choice(len(x), m, replace=False)]; b_ = y[r2.choice(len(y), m, replace=False)]
        kxx = (a_ @ a_.T / d + 1) ** 3; kyy = (b_ @ b_.T / d + 1) ** 3; kxy = (a_ @ b_.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


fr = dfeat(hold_real); fb = dfeat(before); fa = dfeat(after)
mk = min(500, len(fr) - 1, len(fb) - 1)
kid_b = kid(fr, fb, m=mk); kid_a = kid(fr, fa, m=mk)


def auc_rf(realu8, fakeu8, epochs=3):
    X = torch.cat([realu8, fakeu8]); y = torch.cat([torch.ones(len(realu8)), torch.zeros(len(fakeu8))]).to(dev)
    perm = torch.randperm(len(X), device=dev); X = X[perm]; y = y[perm]; ntr = int(0.8 * len(X))
    net = nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 1)).to(dev)
    op = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(epochs):
        for i in range(0, ntr, 128):
            xb = to_t(X[i:min(i + 128, ntr)]); yb = y[i:min(i + 128, ntr)]
            l_ = F.binary_cross_entropy_with_logits(net(xb).squeeze(1), yb); op.zero_grad(); l_.backward(); op.step()
    with torch.no_grad():
        s = torch.cat([net(to_t(X[i:i + 512])).squeeze(1) for i in range(ntr, len(X), 512)]).cpu().numpy(); t = y[ntr:].cpu().numpy()
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); npos = t.sum(); nneg = len(t) - npos
    return float((r[t == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


auc_b = auc_rf(hold_real, before); auc_a = auc_rf(hold_real, after)


def contrast(u8):
    f = u8.float().flatten(1); return (f.max(1).values - f.median(1).values).cpu().numpy()


def argmax_xy(u8):
    f = u8.float().flatten(1).argmax(1).cpu().numpy(); return np.stack([f // 80, f % 80], 1)


ev_np = ev_idx.cpu().numpy(); syn_hot = is_syn[ev_np] & is_hot[ev_np]; syn_neg = is_syn[ev_np] & ~is_hot[ev_np]
cb = contrast(before); ca = contrast(after)
ratio_hot = float(np.median(ca[syn_hot] / np.maximum(cb[syn_hot], 1))) if syn_hot.any() else None
ratio_neg = float(np.median(ca[syn_neg] / np.maximum(cb[syn_neg], 1))) if syn_neg.any() else None
shift = float(np.median(np.linalg.norm(argmax_xy(after)[syn_hot] - argmax_xy(before)[syn_hot], axis=1))) if syn_hot.any() else None
blk_ok = bool(torch.equal(before[before <= 8], after[before <= 8]))
mad = float((after.float() - before.float()).abs().mean().item())
m = {'cfg': vars(a), 'kid_before': kid_b, 'kid_after': kid_a, 'auc_real_vs_before': auc_b, 'auc_real_vs_after': auc_a,
     'hot_contrast_ratio_median': ratio_hot, 'neg_contrast_ratio_median': ratio_neg, 'hot_peak_shift_px_median': shift,
     'black_unchanged': blk_ok, 'mean_abs_change': mad, 'n_eval': int(n_ev), 'secs': round(time.time() - t0, 1)}
(OUT / 'metrics.json').write_text(json.dumps(m, indent=1), encoding='utf-8')
r3 = np.random.default_rng(3)
hi = np.where(syn_hot)[0]; ni = np.where(syn_neg)[0]; ri_ = np.where(~is_syn[ev_np])[0]
pick = np.concatenate([r3.choice(hi, min(12, len(hi)), replace=False), r3.choice(ni, min(6, len(ni)), replace=False), r3.choice(ri_, min(6, len(ri_)), replace=False)])
np.savez_compressed(OUT / 'samples.npz', real=hold_real[:24].cpu().numpy(), before=before[pick].cpu().numpy(), after=after[pick].cpu().numpy(),
                    kind=np.array(['hot'] * min(12, len(hi)) + ['neg'] * min(6, len(ni)) + ['realtrain'] * min(6, len(ri_))))
log('metrics', json.dumps(m))
(OUT / 'DONE').write_text('ok', encoding='utf-8')
