# 經 stdin 送到 5090（只讀）：第二階段轉移檢驗的正對照，先單獨量——直接用真實熱點堆對亮的正常堆的訓練部分（hot_tr 對 low_tr）
#   訓練和 gan_refine_cond.py 同一個小分類器（12 輪、少的一類重複抽到一樣多），打評估部分（hot_ho 對 low_ho）的 AUC；三個種子看波動。
#   另算「熱點堆對從沒判熱」（hot_ho 對 never_ho）當參考（那對的差別主要是亮不亮）。
import csv, json, pathlib, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
P = json.loads((REL / 'gan_pools.json').read_text(encoding='utf-8'))
te = ROOT / 'runs' / 'submit' / 'v5c' / 'crops_ir'
real = np.load(te / 'crops_IR.npy', mmap_mode='r')
kidx = {pathlib.Path(r['key']).stem + '|' + r['obj']: int(r['idx']) for r in csv.DictReader(open(te / 'manifest_IR.csv', encoding='utf-8'))}
dev = 'cuda'


def pool(name):
    ix = sorted(kidx[k] for k in P[name] if k in kidx)
    return torch.from_numpy(np.ascontiguousarray(real[ix, 0])).to(dev)


RH, RL, RN, EH, EL, EN = (pool(n) for n in ('hot_tr', 'low_tr', 'never_tr', 'hot_ho', 'low_ho', 'never_ho'))


def to_t(u8):
    return (u8.float() / 127.5 - 1.0).unsqueeze(1)


def auc(a, b):
    v = np.concatenate([a, b]); r = v.argsort().argsort().astype(float) + 1
    return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def run(Pp, Nn, tests, seed, epochs=12):
    torch.manual_seed(seed)
    if len(Pp) < len(Nn):
        Pp = Pp[torch.randint(0, len(Pp), (len(Nn),), device=dev)]
    X = torch.cat([Pp, Nn]); y = torch.cat([torch.ones(len(Pp)), torch.zeros(len(Nn))]).to(dev)
    net = nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 1)).to(dev)
    op = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(X), 128):
            b = perm[i:i + 128]; l_ = F.binary_cross_entropy_with_logits(net(to_t(X[b])).squeeze(1), y[b]); op.zero_grad(); l_.backward(); op.step()
    out = {}
    with torch.no_grad():
        for name, A_, B_ in tests:
            out[name] = round(auc(net(to_t(A_)).squeeze(1).cpu().numpy(), net(to_t(B_)).squeeze(1).cpu().numpy()), 4)
    return out


res = {'sizes': {n: int(len(t)) for n, t in zip(('hot_tr', 'low_tr', 'never_tr', 'hot_ho', 'low_ho', 'never_ho'), (RH, RL, RN, EH, EL, EN))}}
res['hot_vs_low'] = [run(RH, RL, [('hot_ho_vs_low_ho', EH, EL)], s) for s in range(3)]
res['hot_vs_never'] = [run(RH, RN[torch.randperm(len(RN), device=dev)[:2000]], [('hot_ho_vs_never_ho', EH, EN)], s) for s in range(3)]
print(json.dumps(res, ensure_ascii=False))
