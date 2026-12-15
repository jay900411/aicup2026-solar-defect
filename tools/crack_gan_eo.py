"""可見光（EO）合成裂縫的對抗式精修（12/03 晚：假裂縫先畫、再給 GAN 對照測試集修）。
沿用熱點段 0 精修器 g1 的架構與損失（tools/seg0_blob/gan_refine_2f.py：CUT 式 PatchNCE＋多尺度 PatchGAN＋低頻保持），改成三色：
- 合成那一側：crack_synth_eo.py 第四版的模組小塊（畫了的 P、對照 N；112×192，長邊直放）。
- 真實那一側：測試集可見光影格上、我們自己提交檔（--boxes）每個模組框拉正的小塊；**不讀任何標註**。依影格切 80%／20%，判別器只看 80%。
- 精修後存 P、N 與「同一片沒畫的雙生 U」三種小塊；之後由 compose_pair 只把「精修後−精修前」的改動量疊回原圖（原圖不重取樣）。
自動量（不用任何標註）：KID（DINOv2）與真假小分類器 AUC 的精修前後；**畫痕存活**：每一對 s＝mean|G(P)−G(U)|／mean|P−U|（畫痕遮罩內），
依型別報中位數與 s<0.5 的比例——存活不了的型別等於把正常板標成裂縫，不能直接拿去訓練。
輸出（不覆寫）：runs/synth_keep/aicup_synth/crack_gan/<cfg>/{G_ema.pt, metrics.json, refined/*.png, preview_real_vs_final.png, diag_before_after.png, train.log, DONE}
  <ROOT>/envs/py311/python.exe -I -B -u -X utf8 crack_gan_eo.py --cfg e1 --boxes <v49b.json> --iters 10000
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


def need(ok, msg):
    if not ok: raise SystemExit(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True); ap.add_argument('--boxes', required=True); ap.add_argument('--boxes-sha256', required=True)
    ap.add_argument('--synth', default='runs/synth_keep/aicup_synth/crack_eo_v4')
    ap.add_argument('--ngf', type=int, default=64); ap.add_argument('--nb', type=int, default=9)
    ap.add_argument('--lam-nce', type=float, default=1.0); ap.add_argument('--lam-low', type=float, default=5.0)
    ap.add_argument('--iters', type=int, default=10000); ap.add_argument('--bs', type=int, default=16); ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--real-max', type=int, default=16000)
    ap.add_argument('--smoke', type=int, default=0, help='>0：只跑這麼多步、評估用小樣本，量速度與顯存用')
    ap.add_argument('--cpu-check', action='store_true', help='CPU 走完整條路徑（12 對、6 張測試影格、2 步），輸出到 cache/tmp，之後刪')
    ap.add_argument('--load-g', default='', help='相對 SP_ROOT 的 G_ema.pt：載入後跳過訓練，只做精修、評估、預覽（訓練後階段被中斷時補跑）')
    ap.add_argument('--eval-bs', type=int, default=64, help='精修與特徵抽取的批次（訓練後階段的顯存尖峰）')
    a = ap.parse_args()
    out = (ROOT/'cache/tmp'/f'crackgan_cpucheck_{a.cfg}') if a.cpu_check else A/'crack_gan'/(a.cfg + ('_smoke' if a.smoke else ''))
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

    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = 'cpu' if a.cpu_check else 'cuda'
    man = json.loads((sd/'manifest.json').read_bytes()); rows = man['rows']; need(man['patch_wh'] == [cs.PW, cs.PH], 'patch size differs')
    if a.cpu_check:
        keep_pairs = sorted({r['pair'] for r in rows})[:12]; rows = [r for r in rows if r['pair'] in keep_pairs]; a.bs = 2; a.real_max = 64
    pos = [r for r in rows if r['label'] == 'crack']; neg = [r for r in rows if r['label'] != 'crack']
    rd = lambda rel, flag=cv2.IMREAD_COLOR: cv2.imread(str(sd/rel), flag)
    P = np.stack([rd(r['patch']) for r in pos]); U = np.stack([rd(r['twin']) for r in pos]); N = np.stack([rd(r['patch']) for r in neg])
    M = np.stack([rd(r['mask'], cv2.IMREAD_GRAYSCALE) > 0 for r in pos]); kinds = np.array([r['kind'] for r in pos])
    sim = np.concatenate([P, N]); S = torch.from_numpy(sim).to(dev)                      # uint8 [n,H,W,3]
    # 真實：測試集可見光模組（我們的框），依影格切 80/20
    boxes = json.loads(braw); keys = sorted(k for k in boxes if '/EO/' in k)
    if a.cpu_check: keys = keys[:6]
    rng = np.random.default_rng(12345); hold = set(rng.choice(keys, size=max(1, len(keys)//5), replace=False).tolist())
    tr_l, ho_l = [], []
    for k in keys:
        img = cv2.imread(str(TEST/k), cv2.IMREAD_COLOR); need(img is not None, 'unreadable ' + k)
        for o in boxes[k]: (ho_l if k in hold else tr_l).append(cs.rectify(img, np.asarray(o['points'], np.float32), np, cv2))
    tr_l = np.stack(tr_l); ho_l = np.stack(ho_l)
    if len(tr_l) > a.real_max: tr_l = tr_l[np.sort(rng.choice(len(tr_l), a.real_max, replace=False))]
    RT = torch.from_numpy(tr_l).to(dev); RH = torch.from_numpy(ho_l[np.sort(rng.choice(len(ho_l), min(len(ho_l), 4000), replace=False))]).to(dev)
    log('sim', tuple(S.shape), 'pos', len(pos), 'neg', len(neg), 'real train', tuple(RT.shape), 'real holdout', tuple(RH.shape), 'frames', len(keys), 'holdout frames', len(hold))

    def to_t(u8): return (u8.float()/127.5 - 1.0).permute(0, 3, 1, 2)                   # → [B,3,H,W]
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
    with torch.no_grad(): _, fs0 = G.feats(torch.zeros(1, 3, cs.PH, cs.PW, device=dev))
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
                b = u8[i:i+bs]; x = to_t(b); y = torch.where(black(b), x, Gm(x)); res.append(to_u8(y))
        return torch.cat(res)

    cuda = dev == 'cuda'; peak = (lambda: torch.cuda.max_memory_allocated()/2**30) if cuda else (lambda: 0.)
    iters = 0 if a.load_g else (2 if a.cpu_check else (a.smoke or a.iters)); t0 = time.time()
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

    # ---------- 精修全部合成小塊並存檔 ----------
    Pr = refine(G_ema, torch.from_numpy(P).to(dev)).cpu().numpy(); Ur = refine(G_ema, torch.from_numpy(U).to(dev)).cpu().numpy()
    Nr = refine(G_ema, torch.from_numpy(N).to(dev)).cpu().numpy(); (out/'refined').mkdir()
    for r, x in zip(pos, Pr): need(cv2.imwrite(str(out/'refined'/pathlib.Path(r['patch']).name), x), 'png write failed')
    for r, x in zip(pos, Ur): need(cv2.imwrite(str(out/'refined'/pathlib.Path(r['twin']).name), x), 'png write failed')
    for r, x in zip(neg, Nr): need(cv2.imwrite(str(out/'refined'/pathlib.Path(r['patch']).name), x), 'png write failed')

    # ---------- 評估（不用任何標註） ----------
    dP = np.abs(P.astype(np.int16) - U.astype(np.int16)).max(-1); dR = np.abs(Pr.astype(np.int16) - Ur.astype(np.int16)).max(-1)
    surv = np.array([dR[i][M[i]].mean()/max(dP[i][M[i]].mean(), 1e-6) for i in range(len(pos))])
    by_kind = {k: dict(median=float(np.median(surv[kinds == k])), frac_below_half=float((surv[kinds == k] < .5).mean()), n=int((kinds == k).sum()))
               for k in sorted(set(kinds))}
    import timm
    os.environ['HF_HUB_OFFLINE'] = '1'
    dino = timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True, dynamic_img_size=True).to(dev).eval()
    mean = torch.tensor([.485, .456, .406], device=dev).view(1, 3, 1, 1); std = torch.tensor([.229, .224, .225], device=dev).view(1, 3, 1, 1)

    def dfeat(u8):
        res = []
        with torch.no_grad():
            for i in range(0, len(u8), a.eval_bs):
                t = u8[i:i+a.eval_bs].float().div(255).flip(-1).permute(0, 3, 1, 2)       # BGR→RGB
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
        return float((r[t == 1].sum() - npos*(npos + 1)/2)/(npos*nneg))

    n_ev = min(2000 if a.smoke else 2400, len(sim), len(RH)); ev = np.random.default_rng(7).choice(len(sim), n_ev, replace=False)
    before = torch.from_numpy(sim[ev]).to(dev); after = torch.from_numpy(np.concatenate([Pr, Nr])[ev]).to(dev)
    fr, fb, fa = dfeat(RH), dfeat(before), dfeat(after); mk = min(500, len(fr) - 1, len(fb) - 1)
    m = {'cfg': vars(a), 'kid_before': kid(fr, fb, m=mk), 'kid_after': kid(fr, fa, m=mk),
         'auc_real_vs_before': auc_rf(RH, before), 'auc_real_vs_after': auc_rf(RH, after),
         'survival_by_kind': by_kind, 'mean_abs_change_pos': float(np.abs(Pr.astype(np.int16) - P.astype(np.int16)).mean()),
         'mean_abs_change_neg': float(np.abs(Nr.astype(np.int16) - N.astype(np.int16)).mean()),
         'peak_GiB': peak(), 'secs': round(time.time() - t0, 1), 'boxes_sha256': a.boxes_sha256, 'loaded_g_sha256': loaded_sha}
    (out/'metrics.json').write_text(json.dumps(m, indent=1), encoding='utf-8'); log('metrics', json.dumps(m))

    # ---------- 目視用的兩區圖（真實／最終合成）＋另一張診斷圖（精修前後） ----------
    from vlm_train_ir_aug import crop
    from spkit.data.labelme import load_train_gt
    from spkit.data.splits import load_groups
    tr = ROOT/'data/train/9_16_train_set/train'; gt = load_train_gt(str(tr), modalities=('EO',))
    groups = load_groups(str(ROOT/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
    byg = {}
    for kk, v in sorted(gt.items()):
        for j, o in enumerate(v):
            if o['label'] == 'crack' and len(o['points']) >= 2: byg.setdefault(groups.get(pathlib.Path(kk).stem), []).append((kk, j))
    rr = np.random.default_rng(7); top = []
    for g in ('G01', 'G04', 'G07'):
        for i in rr.choice(len(byg[g]), 2, replace=False):
            kk, j = byg[g][i]; im = cv2.imread(str(tr/'EO/image'/pathlib.Path(kk).name), cv2.IMREAD_COLOR)
            x = cv2.resize(crop(im, cs.quad_of(gt[kk][j], np, cv2)), (224, 224)); cv2.putText(x, f'REAL {g}', (4, 18), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2); top.append(x)
    idx_of = {r['row']: i for i, r in enumerate(pos)}; nidx = {r['row']: i for i, r in enumerate(neg)}
    def delta(r):
        if r['label'] == 'crack': i = idx_of[r['row']]; return Pr[i].astype(np.int16) - P[i].astype(np.int16)
        i = nidx[r['row']]; return Nr[i].astype(np.int16) - N[i].astype(np.int16)
    bot, diag = [], []
    for kind in ('spot', 'break', 'arc'):
        for r0 in [r for r in pos if r['kind'] == kind][:2]:
            im = cv2.imread(str(ROOT/'data/train/9_16_train_set/train/EO/image'/pathlib.Path(r0['source']).name), cv2.IMREAD_COLOR)
            pr = [r for r in rows if r['pair'] == r0['pair']]; wpng = cv2.imread(str(sd/r0['window_png']), cv2.IMREAD_COLOR)
            fin = crop(cs.compose_pair(im, pr, lambda r: wpng, delta, np, cv2), np.asarray(r0['quad'], np.float32))
            raw = crop(cs.compose_pair(im, pr, lambda r: wpng, None, np, cv2), np.asarray(r0['quad'], np.float32))
            x = cv2.resize(fin, (224, 224)); cv2.putText(x, f'FINAL SYNTH {kind}', (4, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 2); bot.append(x)
            diag.append(np.hstack([cv2.resize(raw, (224, 224)), cv2.resize(fin, (224, 224))]))
    cv2.imwrite(str(out/'preview_real_vs_final.png'), np.vstack([np.hstack(top), np.hstack(bot)]))
    cv2.imwrite(str(out/'diag_before_after.png'), np.vstack([np.hstack(diag[i:i+2]) for i in range(0, len(diag), 2)]))
    (out/'DONE').write_text('DONE exit=0\n', encoding='ascii'); log('DONE')


if __name__ == '__main__': main()
