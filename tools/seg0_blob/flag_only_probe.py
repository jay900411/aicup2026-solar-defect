# 本機（12/01）：產生遠端程式 flag_only_probe_remote.py——段 0「兩邊都是旗標」的對照（flag_only_pools.py 的高／低拿掉型量測群），
#   一半群訓練、另一半群評估（A→B、B→A），看「真熱點旗標」和「誤報旗標」在段 0 像素上有沒有學得到、又能跨群推廣的差別。
#   這是對抗式精修第二階段要不要改成「兩邊都是旗標」當目標之前最便宜的檢查（12/01：先重建只含旗標的兩堆、先量再花 GPU）。
#   兩種學法：(a) 和群訓練分類器同一個三層小卷積網路（12 輪、少的一類重複抽、三個種子）；(b) DINOv2 CLS 特徵＋邏輯迴歸（L2，三個強度取中間）。
# 判讀（寫在執行前；這是診斷，不是上傳關卡）：
#   兩個方向的平均 AUC 要 ≥ 同一半上 2f／2fganall 的 AUC＋0.03（2f：A 半 0.662、B 半 0.644；2fganall：0.638、0.656），
#   才算「有 2f 以外、學得到的差別」→ 第二階段改用兩邊都是旗標的目標重跑；否則旗標內的差別多半不是這些像素學得到的，精修線不再往「旗標內挑誤報」投 GPU。
import json
import os
import pathlib

W = pathlib.Path(__file__).resolve().parents[2]
T = pathlib.Path(os.environ['AICUP_WORK'])
src = (W / 'tools/seg0_blob/flag_only_pools.py').read_text(encoding='utf-8')
g = {'__name__': 'fop', '__file__': str(W / 'tools/seg0_blob/flag_only_pools.py')}
exec(compile(src[:src.index("S = json.loads((J / 'seg0_all_ef.json')")], 'flag_only_prefix', 'exec'), g)
high_b, low_b, amb = g['high_b'], g['low_b'], g['amb']
hn = sorted(n for n, m, h in high_b); ln = sorted(n for n, m, h in low_b)
sets = {'HA': set().union(*(m for n, m, h in high_b if n in hn[0::2])) - amb, 'HB': set().union(*(m for n, m, h in high_b if n in hn[1::2])) - amb,
        'LA': set().union(*(m for n, m, h in low_b if n in ln[0::2])) - amb, 'LB': set().union(*(m for n, m, h in low_b if n in ln[1::2])) - amb}
sets['HA'] -= sets['HB']; sets['LA'] -= sets['LB']
print({k: len(v) for k, v in sets.items()})
# 12/01 第二版（第一版沒做實體／影格隔離，DINO 探針 A 半 0.86 超過完美上限約 0.70，可能學到同一片板子或同一張影格的長相）：
#   MODE＝'entity'：評估那一半拿掉「同一片板子（seg0_clusters_r08）在訓練那一半出現過」的；MODE＝'frame'：拿掉同一張影格在訓練那一半出現過的。
#   兩個方向各自過濾（A→B 時過濾 B 半、B→A 時過濾 A 半），所以輸出四組集合：HA LA HB LB（訓練用，不過濾）＋ HBt LBt HAt LAt（評估用，已過濾）。
import sys  # noqa: E402
MODE = sys.argv[1] if len(sys.argv) > 1 else 'none'
cl = json.loads((T / 'v17/rankens/research_20261113/seg0_clusters_r08.json').read_text(encoding='utf-8'))['clusters']
ent = {f'{pathlib.Path(k).stem}|{int(i)}': f'e{ci}' for ci, m_ in enumerate(cl) for k, i in m_}
unit = (lambda k: ent.get(k, k)) if MODE == 'entity' else ((lambda k: k.split('|')[0]) if MODE == 'frame' else (lambda k: k))
uA = {unit(k) for k in sets['HA'] | sets['LA']}; uB = {unit(k) for k in sets['HB'] | sets['LB']}
sets['HBt'] = {k for k in sets['HB'] if unit(k) not in uA}; sets['LBt'] = {k for k in sets['LB'] if unit(k) not in uA}
sets['HAt'] = {k for k in sets['HA'] if unit(k) not in uB}; sets['LAt'] = {k for k in sets['LA'] if unit(k) not in uB}
print('MODE', MODE, {k: len(v) for k, v in sets.items()})
body = r'''# 經 stdin 送到 5090（只讀）：段 0 兩邊都是旗標的對照，一半群訓練、另一半群評估。見 tools/seg0_blob/flag_only_probe.py 檔頭。
import csv, json, os, pathlib, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = pathlib.Path(sys.executable).parents[2]
SETS = json.loads(SETS_JSON)
te = ROOT / 'runs' / 'submit' / 'v5c' / 'crops_ir'
real = np.load(te / 'crops_IR.npy', mmap_mode='r')
kidx = {pathlib.Path(r['key']).stem + '|' + r['obj']: int(r['idx']) for r in csv.DictReader(open(te / 'manifest_IR.csv', encoding='utf-8'))}
dev = 'cuda'
X = {k: torch.from_numpy(np.ascontiguousarray(real[sorted(kidx[x] for x in v if x in kidx), 0])).to(dev) for k, v in SETS.items()}
print('sizes', {k: int(len(v)) for k, v in X.items()}, flush=True)
def to_t(u8):
    return (u8.float() / 127.5 - 1.0).unsqueeze(1)
def auc(a, b):
    v = np.concatenate([a, b]); r = v.argsort().argsort().astype(float) + 1
    return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))
def cnn(Pp, Nn, Th, Tl, seed):
    torch.manual_seed(seed)
    if len(Pp) < len(Nn):
        Pp = Pp[torch.randint(0, len(Pp), (len(Nn),), device=dev)]
    elif len(Nn) < len(Pp):
        Nn = Nn[torch.randint(0, len(Nn), (len(Pp),), device=dev)]
    Xt = torch.cat([Pp, Nn]); y = torch.cat([torch.ones(len(Pp)), torch.zeros(len(Nn))]).to(dev)
    net = nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 1)).to(dev)
    op = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(12):
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(Xt), 128):
            b = perm[i:i + 128]; l_ = F.binary_cross_entropy_with_logits(net(to_t(Xt[b])).squeeze(1), y[b]); op.zero_grad(); l_.backward(); op.step()
    with torch.no_grad():
        return round(auc(net(to_t(Th)).squeeze(1).cpu().numpy(), net(to_t(Tl)).squeeze(1).cpu().numpy()), 4)
res = {'cnn': {'A_to_B': [cnn(X['HA'], X['LA'], X['HBt'], X['LBt'], s) for s in range(3)],
               'B_to_A': [cnn(X['HB'], X['LB'], X['HAt'], X['LAt'], s) for s in range(3)]}}
import timm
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
Fe = {k: feat(v) for k, v in X.items()}
def probe(Pp, Nn, Th, Tl, wd):
    Xt = torch.cat([Pp, Nn]); mu = Xt.mean(0); sd = Xt.std(0) + 1e-6
    Xt = (Xt - mu) / sd; y = torch.cat([torch.ones(len(Pp)), torch.zeros(len(Nn))]).to(dev)
    w = torch.cat([torch.full((len(Pp),), len(Nn) / len(Xt)), torch.full((len(Nn),), len(Pp) / len(Xt))]).to(dev)
    lin = nn.Linear(Xt.shape[1], 1).to(dev); op = torch.optim.LBFGS(lin.parameters(), max_iter=200)
    def closure():
        op.zero_grad(); l_ = (F.binary_cross_entropy_with_logits(lin(Xt).squeeze(1), y, reduction='none') * w).sum() / w.sum() + wd * (lin.weight ** 2).sum()
        l_.backward(); return l_
    op.step(closure)
    with torch.no_grad():
        return round(auc(lin((Th - mu) / sd).squeeze(1).cpu().numpy(), lin((Tl - mu) / sd).squeeze(1).cpu().numpy()), 4)
res['dino_probe'] = {f'wd{wd}': {'A_to_B': probe(Fe['HA'], Fe['LA'], Fe['HBt'], Fe['LBt'], wd), 'B_to_A': probe(Fe['HB'], Fe['LB'], Fe['HAt'], Fe['LAt'], wd)}
                     for wd in (1e-3, 1e-2, 1e-1)}
print(json.dumps(res))
'''
body = body.replace('json.loads(SETS_JSON)', 'json.loads(' + repr(json.dumps({k: sorted(v) for k, v in sets.items()})) + ')')
out = T / f'v20/hn_r1/flag_only_probe_{MODE}_remote.py'
out.write_text(body, encoding='utf-8'); print(out)
