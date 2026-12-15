# 經 stdin 送到 5090（只讀＋寫 gan2f/cond_<cfg>/labelcheck.json）：第二階段的標記判準（規格 12/01 07:29 寫定，任何第二階段結果出來前）。
#   DINOv2 CLS 特徵（和 KID 同一套）；熱點中心＝熱點堆訓練部分（180），正常中心＝正常堆訓練部分（從沒判熱與亮的各半，各取 1,000）。
#   每張圖看離哪個中心近。
#   正對照：評估用真熱點堆（49）判「熱」的比例、評估用亮正常堆（225）判「正常」的比例，都要 ≥60%，否則這把尺分不出兩堆 → 標記只能靠目視。
#   判準（正對照過了才判）：精修後合成熱點判「熱」的比例 ≥ 真熱點堆的比例 −0.10；精修後合成負例判「正常」的比例 ≥ 亮正常堆的比例 −0.10。
#   同時報精修前與第一階段（g1）的同一個數。檔頭 CFG 由本機替換（c1／c2／c3）。
import csv, json, os, pathlib, sys
import numpy as np, torch, torch.nn.functional as F
CFG = '__CFG__'
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
D = A / 'gan2f' / f'cond_{CFG}'
if not (D / 'DONE').exists():
    raise SystemExit('not done: ' + str(D))
dev = 'cuda'
src1 = (REL / 'gan_refine_2f.py').read_text(encoding='utf-8')
ns = {}
exec('import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n' + src1[src1.index('class ResBlock'):src1.index('def d_net')], ns)
m1 = json.loads((A / 'gan2f' / 'g1' / 'metrics.json').read_text(encoding='utf-8'))['cfg']
G1 = ns['Gen'](m1['ngf'], m1['nb']).to(dev); G1.load_state_dict(torch.load(A / 'gan2f' / 'g1' / 'G_ema.pt', map_location=dev)); G1.eval()
# 12/01：有 --cond 的組（c5 起）產生器第一層是 2 通道（影像＋類別），要先擴層再載入，精修時帶類別（熱點 +1、正常 −1）。
COND = bool(json.loads((D / 'metrics.json').read_text(encoding='utf-8'))['cfg'].get('cond'))
G2 = ns['Gen'](m1['ngf'], m1['nb']).to(dev)
if COND:
    c = G2.e0[1]; G2.e0[1] = torch.nn.Conv2d(2, c.out_channels, c.kernel_size, c.stride, c.padding).to(dev)
G2.load_state_dict(torch.load(D / 'G_ema.pt', map_location=dev)); G2.eval()
# 12/01 11:38：--two-g 的組（c6 起）熱點用 G_ema.pt、正常用 Gn_ema.pt。
TWO = bool(json.loads((D / 'metrics.json').read_text(encoding='utf-8'))['cfg'].get('two_g'))
G2n = G2
if TWO:
    G2n = ns['Gen'](m1['ngf'], m1['nb']).to(dev); G2n.load_state_dict(torch.load(D / 'Gn_ema.pt', map_location=dev)); G2n.eval()
P = json.loads((REL / 'gan_pools.json').read_text(encoding='utf-8'))
te = ROOT / 'runs' / 'submit' / 'v5c' / 'crops_ir'
real = np.load(te / 'crops_IR.npy', mmap_mode='r')
kidx = {pathlib.Path(r['key']).stem + '|' + r['obj']: int(r['idx']) for r in csv.DictReader(open(te / 'manifest_IR.csv', encoding='utf-8'))}
rng = np.random.default_rng(3)


def pool(name, cap=None):
    ix = sorted(kidx[k] for k in P[name] if k in kidx)
    if cap and len(ix) > cap:
        ix = sorted(rng.choice(ix, cap, replace=False).tolist())
    return torch.from_numpy(np.ascontiguousarray(real[ix, 0])).to(dev)


RH, RN, RL = pool('hot_tr'), pool('never_tr', 1000), pool('low_tr', 1000)
EH, EL = pool('hot_ho'), pool('low_ho')
sim = np.load(A / 'merged2f_s61' / 'crops_IR.npy', mmap_mode='r')
sr = list(csv.DictReader(open(A / 'merged2f_s61' / 'manifest_IR.csv', encoding='utf-8')))
syn = np.array([r['key'].startswith('synth') for r in sr]); hot = np.array([r['label'] == 'hotspot' for r in sr])
ip = np.sort(rng.choice(np.where(syn & hot)[0], 1500, replace=False)); inn = np.sort(rng.choice(np.where(syn & ~hot)[0], 1500, replace=False))
P0 = torch.from_numpy(np.ascontiguousarray(sim[ip, 0])).to(dev); N0 = torch.from_numpy(np.ascontiguousarray(sim[inn, 0])).to(dev)


def refine(Gm, u8, bs=64, lab=None):
    out = []
    with torch.no_grad():
        for i in range(0, len(u8), bs):
            x8 = u8[i:i + bs]; x = (x8.float() / 127.5 - 1.0).unsqueeze(1)
            xin = x if lab is None else torch.cat([x, torch.full_like(x, float(lab))], 1)
            h, _ = Gm.feats(xin); y = (x + torch.tanh(Gm.dec(h))).clamp(-1, 1); y = torch.where((x8 <= 8).unsqueeze(1), x, y)
            out.append(((y.squeeze(1) + 1) * 127.5).round().clamp(0, 255).to(torch.uint8))
    return torch.cat(out)


P1, N1 = refine(G1, P0), refine(G1, N0)
P2, N2 = refine(G2, P0, lab=1 if COND else None), refine(G2n, N0, lab=-1 if COND else None)
import timm  # noqa: E402
os.environ['HF_HUB_OFFLINE'] = '1'
dino = timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True, dynamic_img_size=True).to(dev).eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def feat(u8):
    out = []
    with torch.no_grad():
        for i in range(0, len(u8), 64):
            t = u8[i:i + 64].float().div(255).unsqueeze(1).repeat(1, 3, 1, 1)
            t = F.interpolate(t, size=(224, 140), mode='bilinear', align_corners=False)
            out.append(dino.forward_features((t - mean) / std)[:, 0].float())
    return torch.cat(out)


mu_h = feat(RH).mean(0); mu_n = torch.cat([feat(RN), feat(RL)]).mean(0)


def frac_hot(u8):
    f = feat(u8)
    return float(((f - mu_h).norm(dim=1) < (f - mu_n).norm(dim=1)).float().mean())


res = {'cfg': CFG, 'cond': COND, 'two_g': TWO, 'control_real_hot_as_hot': round(frac_hot(EH), 3), 'control_bright_normal_as_normal': round(1 - frac_hot(EL), 3)}
res['control_pass'] = res['control_real_hot_as_hot'] >= 0.6 and res['control_bright_normal_as_normal'] >= 0.6
for tag, Pp, Nn in (('before', P0, N0), ('stage1_g1', P1, N1), ('stage2', P2, N2)):
    res[tag] = {'synth_hot_as_hot': round(frac_hot(Pp), 3), 'synth_neg_as_normal': round(1 - frac_hot(Nn), 3)}
if res['control_pass']:
    res['pass'] = (res['stage2']['synth_hot_as_hot'] >= res['control_real_hot_as_hot'] - 0.10 and
                   res['stage2']['synth_neg_as_normal'] >= res['control_bright_normal_as_normal'] - 0.10)
else:
    res['pass'] = None
(D / 'labelcheck.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
print(json.dumps(res, ensure_ascii=False))
