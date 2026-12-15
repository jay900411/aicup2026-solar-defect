# 在 5090 執行（WMI 背景工作）：段 0 對抗式精修「第二階段」——分類別判別器（12/01 定的目標：熱點要像真熱點，不是熱點的也要像被歸成正常的那部分，
#   形狀、局部亮斑與黑斑也都要調）。規格 docs/spec/gan-refiner-seg0.md「第二階段」。
# 做法：
#   產生器從第一階段（--init，只改質感）的 G_ema 接著訓練；兩個判別器各看一堆段 0 真實切片（第 0 通道，不讀任何標註）：
#     熱點判別器：公開實測命中 ≥0.6 的群的成員（gan_pools.json 的 hot_tr）；
#     正常判別器：從沒判熱、沒量過的模組（never_tr）與命中 ≤0.35 的群的成員（low_tr）各半抽樣。
#   合成熱點正例＋訓練集真實熱點要騙過熱點判別器；合成負例＋訓練集真實正常要騙過正常判別器。
#   內容約束只留 PatchNCE（--lam-nce，可調弱讓形狀能改），不再用第一階段的低頻約束；原本 ≤8 的黑像素不動。
#   判別器只有一百多張熱點真圖 → 兩邊都加同一套可微擴增（平移 ±6 px＋隨機挖洞），不左右翻（段 0 左亮右暗、熱點偏右緣）。
# 評估（不讀標註）：每類 KID（對評估用的那 20%）、轉移檢驗（用精修後的正負例訓練小分類器，打評估用的熱點堆對亮的正常堆，
#   和「精修前」「第一階段」同一套比；完美判斷在這兩堆上的上限約 0.70）、抄襲檢查（精修正例到熱點堆訓練圖的最近距離）。
# 用法：python gan_refine_cond.py --cfg NAME --init g1 --lam-nce 0.5 --iters 15000 [--smoke 200]
# 輸出（不覆寫）：<A>/gan2f/cond_<cfg>/{G_ema.pt, metrics.json, samples.npz, train.log, DONE}
import argparse
import csv
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm as SN

ap = argparse.ArgumentParser()
ap.add_argument('--cfg', required=True); ap.add_argument('--init', default='g1'); ap.add_argument('--lam-nce', type=float, default=0.5)
ap.add_argument('--iters', type=int, default=15000); ap.add_argument('--bs', type=int, default=16); ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--smoke', type=int, default=0)
# --cond（12/01 09:48 加，c1～c3 結果出來後）：產生器多一個輸入通道告訴它這張是熱點（+1）還是正常（−1）。
#   c1～c3 的產生器不知道類別，熱點判別器要的「右緣圓形亮斑」也被加到負例上；給它類別，它才能對兩類做不同的事。
#   第一層卷積從 1 通道擴成 2 通道，新通道的權重從 0 開始（起點和第一階段 g1 完全一樣）。
ap.add_argument('--cond', action='store_true')
# --two-g（12/01 11:34 驗證後加）：--cond 實際上無效——類別通道在整張圖是常數，第一層卷積後只是每通道加常數，緊接的 InstanceNorm 把它減掉；
#   c5 同一批輸入帶 +1／−1 輸出最多差 0.15 灰階（`cond_noop_check_remote.py`）。改成熱點、正常各一個產生器（都從 g1 出發）：
#   熱點產生器只對熱點判別器、正常產生器只對正常判別器，保證兩類做不同的事。存 G_ema.pt（熱點）與 Gn_ema.pt（正常）。
ap.add_argument('--two-g', action='store_true')
a = ap.parse_args()
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
REL = pathlib.Path(__file__).resolve().parent
OUT = A / 'gan2f' / ('cond_' + a.cfg + ('_smoke' if a.smoke else ''))
if (OUT / 'DONE').exists():
    raise SystemExit('exists: ' + str(OUT))
OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / 'train.log', 'a', encoding='utf-8')


def log(*s):
    print(time.strftime('%H:%M:%S') + ' ' + ' '.join(str(x) for x in s), file=LOG, flush=True)


torch.manual_seed(a.seed); np.random.seed(a.seed); dev = 'cuda'
# ---------- 第一階段產生器（同一份程式碼的類別） ----------
src1 = (REL / 'gan_refine_2f.py').read_text(encoding='utf-8')
ns = {}
exec('import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\nfrom torch.nn.utils import spectral_norm as SN\n'
     + src1[src1.index('class ResBlock'):src1.index('G = Gen(')], ns)
Gen, MSD, Head = ns['Gen'], ns['MSD'], ns['Head']
m1 = json.loads((A / 'gan2f' / a.init / 'metrics.json').read_text(encoding='utf-8'))['cfg']
G = Gen(m1['ngf'], m1['nb']).to(dev); G.load_state_dict(torch.load(A / 'gan2f' / a.init / 'G_ema.pt', map_location=dev))
G_ema = Gen(m1['ngf'], m1['nb']).to(dev); G_ema.load_state_dict(G.state_dict()); G_ema.eval()


def expand_e0(Gm):
    c = Gm.e0[1]; nc = nn.Conv2d(2, c.out_channels, c.kernel_size, c.stride, c.padding).to(dev)
    with torch.no_grad():
        nc.weight.zero_(); nc.weight[:, :1] = c.weight; nc.bias.copy_(c.bias)
    Gm.e0[1] = nc


if a.cond:
    expand_e0(G); expand_e0(G_ema)
for p in G_ema.parameters():
    p.requires_grad_(False)
D_hot, D_norm = MSD().to(dev), MSD().to(dev)
with torch.no_grad():
    _, fs0 = G.feats(torch.zeros(1, 2 if a.cond else 1, 128, 80, device=dev))
H = nn.ModuleList([Head(f.shape[1]) for f in fs0]).to(dev)
if a.two_g:
    Gn = Gen(m1['ngf'], m1['nb']).to(dev); Gn.load_state_dict(torch.load(A / 'gan2f' / a.init / 'G_ema.pt', map_location=dev))
    Gn_ema = Gen(m1['ngf'], m1['nb']).to(dev); Gn_ema.load_state_dict(Gn.state_dict()); Gn_ema.eval()
    for p in Gn_ema.parameters():
        p.requires_grad_(False)
    Hn = nn.ModuleList([Head(f.shape[1]) for f in fs0]).to(dev)
else:
    Gn, Gn_ema, Hn = G, G_ema, H
optG = torch.optim.Adam(list(G.parameters()) + list(H.parameters()) + ((list(Gn.parameters()) + list(Hn.parameters())) if a.two_g else []), lr=a.lr, betas=(0.5, 0.999))
optD = torch.optim.Adam(list(D_hot.parameters()) + list(D_norm.parameters()), lr=a.lr, betas=(0.5, 0.999))
# ---------- 資料 ----------
sim = np.load(A / 'merged2f_s61' / 'crops_IR.npy', mmap_mode='r')
sr = list(csv.DictReader(open(A / 'merged2f_s61' / 'manifest_IR.csv', encoding='utf-8')))
S = torch.from_numpy(np.ascontiguousarray(sim[:, 0])).to(dev)
syn = np.array([r['key'].startswith('synth') for r in sr]); hot = np.array([r['label'] == 'hotspot' for r in sr])
POS = torch.from_numpy(np.where(hot)[0]).to(dev); NEG = torch.from_numpy(np.where(~hot)[0]).to(dev)
P = json.loads((REL / 'gan_pools.json').read_text(encoding='utf-8'))
te = ROOT / 'runs' / 'submit' / 'v5c' / 'crops_ir'
real = np.load(te / 'crops_IR.npy', mmap_mode='r')
kidx = {pathlib.Path(r['key']).stem + '|' + r['obj']: int(r['idx']) for r in csv.DictReader(open(te / 'manifest_IR.csv', encoding='utf-8'))}


def pool(name):
    ix = sorted(kidx[k] for k in P[name] if k in kidx)
    return torch.from_numpy(np.ascontiguousarray(real[ix, 0])).to(dev)


RH, RL, RN = pool('hot_tr'), pool('low_tr'), pool('never_tr')
EH, EL, EN = pool('hot_ho'), pool('low_ho'), pool('never_ho')
log('init', a.init, 'G', m1['ngf'], m1['nb'], '| pos', len(POS), 'neg', len(NEG), '| hot_tr', len(RH), 'low_tr', len(RL), 'never_tr', len(RN),
    '| hot_ho', len(EH), 'low_ho', len(EL), 'never_ho', len(EN))


def to_t(u8):
    return (u8.float() / 127.5 - 1.0).unsqueeze(1)


def aug(x):  # 可微擴增：每張各自平移 ±6 px（反射補邊）＋隨機挖一塊 16×16（設成 −1＝黑）；不翻轉
    B_ = x.shape[0]
    xp = F.pad(x, (6, 6, 6, 6), mode='reflect')
    dx = torch.randint(0, 13, (B_,), device=dev); dy = torch.randint(0, 13, (B_,), device=dev)
    gy = (torch.arange(128, device=dev).view(1, 128, 1) + dy.view(-1, 1, 1)).expand(B_, 128, 80)
    gx = (torch.arange(80, device=dev).view(1, 1, 80) + dx.view(-1, 1, 1)).expand(B_, 128, 80)
    out = xp[torch.arange(B_, device=dev).view(-1, 1, 1), 0, gy, gx].unsqueeze(1)
    cy = torch.randint(0, 128 - 16, (B_,), device=dev); cx = torch.randint(0, 80 - 16, (B_,), device=dev)
    yy = torch.arange(128, device=dev).view(1, 128, 1); xx = torch.arange(80, device=dev).view(1, 1, 80)
    hole = ((yy >= cy.view(-1, 1, 1)) & (yy < cy.view(-1, 1, 1) + 16) & (xx >= cx.view(-1, 1, 1)) & (xx < cx.view(-1, 1, 1) + 16)).unsqueeze(1)
    return torch.where(hole, torch.full_like(out, -1.0), out)


def inp(x, lab):
    return x if lab is None else torch.cat([x, lab.view(-1, 1, 1, 1).expand(-1, 1, x.shape[2], x.shape[3]).to(x.dtype)], 1)


def gen(Gm, u8, lab=None):
    x = to_t(u8); h, f = Gm.feats(inp(x, lab))
    y = (x + torch.tanh(Gm.dec(h))).clamp(-1, 1)
    return torch.where((u8 <= 8).unsqueeze(1), x, y), f


def patch_nce(fx, fy, n=256, tau=0.07, heads=None):
    heads = H if heads is None else heads
    loss = 0.0
    for l, (a_, b_) in enumerate(zip(fx, fy)):
        B_, C_, h_, w_ = a_.shape
        idx = torch.randint(0, h_ * w_, (n,), device=dev)
        qa = a_.flatten(2)[:, :, idx].permute(0, 2, 1).reshape(-1, C_); qb = b_.flatten(2)[:, :, idx].permute(0, 2, 1).reshape(-1, C_)
        za = heads[l](qa).detach().view(B_, n, -1); zb = heads[l](qb).view(B_, n, -1)
        logits = torch.bmm(zb, za.transpose(1, 2)) / tau
        loss = loss + F.cross_entropy(logits.reshape(-1, n), torch.arange(n, device=dev).repeat(B_))
    return loss / len(fx)


def hinge_d(D, real_x, fake_x):
    return sum(F.relu(1 - o).mean() for o in D(aug(real_x))) + sum(F.relu(1 + o).mean() for o in D(aug(fake_x)))


def pick(t, n):
    return t[torch.randint(0, len(t), (n,), device=dev)]


iters = a.smoke if a.smoke else a.iters; bs = a.bs
t0 = time.time()
for it in range(1, iters + 1):
    lr = a.lr * (1.0 if it < iters // 2 else max(0.0, 2 * (1 - it / iters)))
    for o in (optG, optD):
        for g_ in o.param_groups:
            g_['lr'] = lr
    xp_u8 = S[pick(POS, bs)]; xn_u8 = S[pick(NEG, bs)]
    LH = torch.ones(bs, device=dev) if a.cond else None; LN = -torch.ones(bs, device=dev) if a.cond else None
    yp, fxp = gen(G, xp_u8, LH); yn, fxn = gen(Gn, xn_u8, LN)
    rh = to_t(pick(RH, bs)); rn = to_t(torch.cat([pick(RN, bs // 2), pick(RL, bs - bs // 2)]))
    dl = hinge_d(D_hot, rh, yp.detach()) + hinge_d(D_norm, rn, yn.detach())
    optD.zero_grad(set_to_none=True); dl.backward(); optD.step()
    adv = -sum(o.mean() for o in D_hot(aug(yp))) - sum(o.mean() for o in D_norm(aug(yn)))
    _, fyp = G.feats(inp(yp, LH)); _, fyn = Gn.feats(inp(yn, LN))
    nce = patch_nce(fxp, fyp) + patch_nce(fxn, fyn, heads=Hn)
    ridt = torch.cat([pick(RH, bs // 2), pick(RN, bs // 4), pick(RL, bs - bs // 2 - bs // 4)])
    LR = torch.cat([torch.ones(bs // 2, device=dev), -torch.ones(bs - bs // 2, device=dev)]) if a.cond else None
    if a.two_g:  # 熱點產生器對真熱點堆、正常產生器對真正常堆做同一性約束
        yr1, fxr1 = gen(G, ridt[:bs // 2]); _, fyr1 = G.feats(yr1)
        yr2, fxr2 = gen(Gn, ridt[bs // 2:]); _, fyr2 = Gn.feats(yr2)
        nce_id = 0.5 * (patch_nce(fxr1, fyr1) + patch_nce(fxr2, fyr2, heads=Hn))
    else:
        yr, fxr = gen(G, ridt, LR); _, fyr = G.feats(inp(yr, LR))
        nce_id = patch_nce(fxr, fyr)
    gl = adv + a.lam_nce * (nce + nce_id)
    optG.zero_grad(set_to_none=True); gl.backward(); optG.step()
    with torch.no_grad():
        dcy = 0.999 if it > 500 else 0.0
        for pe, pg in zip(G_ema.parameters(), G.parameters()):
            pe.mul_(dcy).add_(pg.detach(), alpha=1 - dcy)
        for be, bg in zip(G_ema.buffers(), G.buffers()):
            be.copy_(bg)
        if a.two_g:
            for pe, pg in zip(Gn_ema.parameters(), Gn.parameters()):
                pe.mul_(dcy).add_(pg.detach(), alpha=1 - dcy)
            for be, bg in zip(Gn_ema.buffers(), Gn.buffers()):
                be.copy_(bg)
    if it % 200 == 0 or it == 1:
        log(f'it {it} D {dl.item():.3f} adv {adv.item():.3f} nce {nce.item():.3f} nce_id {nce_id.item():.3f} lr {lr:.2e} {(time.time() - t0) / it:.3f}s/it'
            f' mem {torch.cuda.max_memory_reserved() / 2 ** 30:.1f}GB')
torch.save(G_ema.state_dict(), OUT / 'G_ema.pt')
if a.two_g:
    torch.save(Gn_ema.state_dict(), OUT / 'Gn_ema.pt')
log('train done', round(time.time() - t0, 1), 's')


# ---------- 評估（不讀標註） ----------
def refine(Gm, u8, bsz=64, lab=None):  # 12/01：每批 512 張在卡上有其他工作時會擠爆顯存，改 64
    out = []
    with torch.no_grad():
        for i in range(0, len(u8), bsz):
            ch = u8[i:i + bsz]; l_ = None if lab is None else torch.full((len(ch),), float(lab), device=dev)
            y, _ = gen(Gm, ch, l_); out.append(((y.squeeze(1) + 1) * 127.5).round().clamp(0, 255).to(torch.uint8))
    return torch.cat(out)


G1 = Gen(m1['ngf'], m1['nb']).to(dev); G1.load_state_dict(torch.load(A / 'gan2f' / a.init / 'G_ema.pt', map_location=dev)); G1.eval()
rs = np.random.default_rng(7); nE = 400 if a.smoke else 1500
pe = torch.from_numpy(rs.choice(POS.cpu().numpy(), nE, replace=False)).to(dev); ne = torch.from_numpy(rs.choice(NEG.cpu().numpy(), nE, replace=False)).to(dev)
P0, N0 = S[pe], S[ne]
P1, N1 = refine(G1, P0), refine(G1, N0)
P2, N2 = refine(G_ema, P0, lab=1 if a.cond else None), refine(Gn_ema, N0, lab=-1 if a.cond else None)
import timm  # noqa: E402
os.environ['HF_HUB_OFFLINE'] = '1'
dino = timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True, dynamic_img_size=True).to(dev).eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def dfeat(u8):
    out = []
    with torch.no_grad():
        for i in range(0, len(u8), 64):
            t = u8[i:i + 64].float().div(255).unsqueeze(1).repeat(1, 3, 1, 1)
            t = F.interpolate(t, size=(224, 140), mode='bilinear', align_corners=False)
            out.append(dino.forward_features((t - mean) / std)[:, 0].float())
    return torch.cat(out).cpu().numpy().astype(np.float64)


def kid(x, y, n_sub=50):
    m = min(len(x), len(y), 300) - 1; d = x.shape[1]; vals = []; r2 = np.random.default_rng(0)
    for _ in range(n_sub):
        a_ = x[r2.choice(len(x), m, replace=False)]; b_ = y[r2.choice(len(y), m, replace=False)]
        kxx = (a_ @ a_.T / d + 1) ** 3; kyy = (b_ @ b_.T / d + 1) ** 3; kxy = (a_ @ b_.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return round(float(np.mean(vals)), 4)


fEH, fEN = dfeat(EH), dfeat(torch.cat([EN[:len(EL)], EL]))
res = {'cfg': vars(a), 'init': a.init, 'kid_hot': {}, 'kid_norm': {}}
for tag, Pp, Nn in (('before', P0, N0), ('stage1', P1, N1), ('stage2', P2, N2)):
    res['kid_hot'][tag] = kid(fEH, dfeat(Pp)); res['kid_norm'][tag] = kid(fEN, dfeat(Nn))


def transfer_auc(Pp, Nn, epochs=4, balance=False):
    """用（Pp＝熱點、Nn＝正常）訓練小分類器，打評估用的熱點堆（EH）對亮的正常堆（EL）。完美判斷的上限約 0.70（兩堆純度）。
    balance＝True 時把少的那類重複抽到和多的一樣多（正對照用：熱點堆只有 180 張）。"""
    torch.manual_seed(0)
    if balance and len(Pp) < len(Nn):
        Pp = Pp[torch.randint(0, len(Pp), (len(Nn),), device=dev)]
    X = torch.cat([Pp, Nn]); y = torch.cat([torch.ones(len(Pp)), torch.zeros(len(Nn))]).to(dev)
    net = nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 1)).to(dev)
    op = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(X), 128):
            b = perm[i:i + 128]; l_ = F.binary_cross_entropy_with_logits(net(to_t(X[b])).squeeze(1), y[b]); op.zero_grad(); l_.backward(); op.step()
    with torch.no_grad():
        sh = net(to_t(EH)).squeeze(1).cpu().numpy(); sl = net(to_t(EL)).squeeze(1).cpu().numpy()
    v = np.concatenate([sh, sl]); r = v.argsort().argsort().astype(float) + 1
    return round(float((r[:len(sh)].sum() - len(sh) * (len(sh) + 1) / 2) / (len(sh) * len(sl))), 4)


res['transfer_auc'] = {tag: transfer_auc(Pp, Nn) for tag, Pp, Nn in (('before', P0, N0), ('stage1', P1, N1), ('stage2', P2, N2))}
# 正對照（12/01 06:36 加，看第二階段正式結果前）：直接拿真實的熱點堆／亮的正常堆訓練部分（hot_tr 對 low_tr）訓練同一個小分類器，
#   打同一份評估——這把尺「看得到兩堆差別」時能到多少。正對照接近 0.5 時，這項檢驗量不出第二階段的進步，只能靠目視與上傳。
res['transfer_auc']['real_pools_control'] = transfer_auc(RH, RL, epochs=12, balance=True)
res['transfer_ceiling_note'] = 'hot_ho≈0.6–0.85 純度、low_ho≈0.65–0.95 純度 → 完美判斷約 0.70'


def nn_dist(Q, R):
    q = F.avg_pool2d(Q.float().unsqueeze(1), 4).flatten(1); r_ = F.avg_pool2d(R.float().unsqueeze(1), 4).flatten(1)
    return torch.cdist(q, r_).min(1).values.cpu().numpy()


d_gen = nn_dist(P2[:300], RH); d_ref = nn_dist(EH, RH)
res['copy_check'] = {'gen_to_hot_tr_median': round(float(np.median(d_gen)), 2), 'hot_ho_to_hot_tr_median': round(float(np.median(d_ref)), 2),
                     'frac_gen_closer_than_hot_ho_p5': round(float((d_gen < np.percentile(d_ref, 5)).mean()), 3)}
res['mean_abs_change_stage2_vs_stage1'] = round(float((P2.float() - P1.float()).abs().mean().item()), 3)
(OUT / 'metrics.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
r3 = np.random.default_rng(3)
kinds = np.array(['synth' if syn[i] else 'real' for i in pe.cpu().numpy()])
ip = np.concatenate([r3.choice(np.where(kinds == 'synth')[0], 14, replace=False), r3.choice(np.where(kinds == 'real')[0], 4, replace=False)])
nkinds = np.array(['synth' if syn[i] else 'real' for i in ne.cpu().numpy()])
inn = np.concatenate([r3.choice(np.where(nkinds == 'synth')[0], 14, replace=False), r3.choice(np.where(nkinds == 'real')[0], 4, replace=False)])
real_s = torch.cat([EH[torch.from_numpy(r3.choice(len(EH), 18, replace=False)).to(dev)], EN[torch.from_numpy(r3.choice(len(EN), 9, replace=False)).to(dev)],
                    EL[torch.from_numpy(r3.choice(len(EL), 9, replace=False)).to(dev)]]).cpu().numpy()
np.savez_compressed(OUT / 'samples.npz', real=real_s, real_kind=np.array(['熱點堆'] * 18 + ['正常堆'] * 9 + ['亮的正常堆'] * 9),
                    after=torch.cat([P2[ip], N2[inn]]).cpu().numpy(), before=torch.cat([P0[ip], N0[inn]]).cpu().numpy(),
                    stage1=torch.cat([P1[ip], N1[inn]]).cpu().numpy(),
                    kind=np.array(['condhot_' + k for k in kinds[ip]] + ['condneg_' + k for k in nkinds[inn]]))
log('metrics', json.dumps(res, ensure_ascii=False))
(OUT / 'DONE').write_text('ok', encoding='utf-8')
