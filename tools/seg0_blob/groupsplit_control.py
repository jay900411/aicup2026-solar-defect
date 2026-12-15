# 本機（12/01）：產生遠端程式 groupsplit_control_remote_run.py——「熱點堆對亮正常堆」的差別，是能推廣的熱點線索，還是「群的長相」？
# 緣起：依實體分的正對照 AUC 0.735／0.813／0.791，超過兩堆純度算出的完美判斷上限（約 0.73），可能學到挑選方式的特徵。
# 做法：熱點六群、亮正常十三群各分兩半（A／B，依群名固定分）；成員若在兩半的群都出現就兩邊都不用；
#   用 A 半的群訓練（熱點 A 對 亮正常 A），打 B 半的群（熱點 B 對 亮正常 B），再反過來；同一片板子（實體）若在訓練那半出現過，就從評估裡拿掉。
#   小分類器和 gan_refine_cond.py 的轉移檢驗相同（12 輪、少的一類重複抽、三個種子）。
# 判讀（寫在執行前；這是診斷）：兩個方向的平均 AUC ≥0.65 → 熱點堆對亮正常堆有能跨群推廣的線索，第二階段照原設計；
#   ≤0.58 → 差別主要是群的長相，第二階段的兩個判別器會學到挑選方式的特徵——照實記錄，改設計（例如只用跨群一致的部分）再跑。中間 → 未定，照原設計但明說。
import json
import os
import pathlib

W = pathlib.Path(__file__).resolve().parents[2]
src = (W / 'tools/seg0_blob/fusion_llp.py').read_text(encoding='utf-8')
g = {'__name__': 'fl', '__file__': str(W / 'tools/seg0_blob/fusion_llp.py')}
exec(compile(src[:src.index('ALL = list(range(len(NAMES)))')], 'fusion_llp_prefix', 'exec'), g)
bags = g['bags']
T = pathlib.Path(os.environ['AICUP_WORK'])
HOT_A = ['v18_rmframe201', 'v29a', 'v29d']; HOT_B = ['v33c_g43', 'v36b60', 'v42a_edge30']
low_groups = sorted(n for n, mem, h in bags if h <= 0.35)
LOW_A = low_groups[0::2]; LOW_B = low_groups[1::2]
mem = {n: set(m) for n, m, h in bags}
hot_all = set().union(*(mem[n] for n in HOT_A + HOT_B)); low_all = set().union(*(mem[n] for n in LOW_A + LOW_B))
amb = hot_all & low_all


def half(groups):
    return set().union(*(mem[n] for n in groups)) - amb


hA, hB, lA, lB = half(HOT_A), half(HOT_B), half(LOW_A), half(LOW_B)
cross = (hA | lA) & (hB | lB)
hA, hB, lA, lB = hA - cross, hB - cross, lA - cross, lB - cross
cl = json.loads((T / 'v17/rankens/research_20261113/seg0_clusters_r08.json').read_text(encoding='utf-8'))['clusters']
ent = {}
for ci, m_ in enumerate(cl):
    for k, i in m_:
        ent[f'{pathlib.Path(k).stem}|{int(i)}'] = f'e{ci}'
E = lambda s: {ent.get(k, k) for k in s}  # noqa: E731
eA, eB = E(hA | lA), E(hB | lB)
spec = {'A_train_hot': sorted(hA), 'A_train_low': sorted(lA), 'B_test_hot': sorted(k for k in hB if ent.get(k, k) not in eA),
        'B_test_low': sorted(k for k in lB if ent.get(k, k) not in eA),
        'B_train_hot': sorted(hB), 'B_train_low': sorted(lB), 'A_test_hot': sorted(k for k in hA if ent.get(k, k) not in eB),
        'A_test_low': sorted(k for k in lA if ent.get(k, k) not in eB)}
print({k: len(v) for k, v in spec.items()}, '| 低群 A', LOW_A, '| 低群 B', LOW_B)
body = (W / 'tools/seg0_blob/transfer_control_remote.py').read_text(encoding='utf-8')
body = body[:body.index("RH, RL, RN, EH, EL, EN")]
body += r'''
SPEC = json.loads(SPEC_JSON)
def pk(keys):
    ix = sorted(kidx[k] for k in keys if k in kidx)
    return torch.from_numpy(np.ascontiguousarray(real[ix, 0])).to(dev)
def to_t(u8):
    return (u8.float() / 127.5 - 1.0).unsqueeze(1)
def auc(a, b):
    v = np.concatenate([a, b]); r = v.argsort().argsort().astype(float) + 1
    return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))
def run(Pp, Nn, Th, Tl, seed, epochs=12):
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
    with torch.no_grad():
        return round(auc(net(to_t(Th)).squeeze(1).cpu().numpy(), net(to_t(Tl)).squeeze(1).cpu().numpy()), 4)
res = {'sizes': {k: len(v) for k, v in SPEC.items()}}
res['A_to_B'] = [run(pk(SPEC['A_train_hot']), pk(SPEC['A_train_low']), pk(SPEC['B_test_hot']), pk(SPEC['B_test_low']), s) for s in range(3)]
res['B_to_A'] = [run(pk(SPEC['B_train_hot']), pk(SPEC['B_train_low']), pk(SPEC['A_test_hot']), pk(SPEC['A_test_low']), s) for s in range(3)]
res['mean'] = round(float(np.mean(res['A_to_B'] + res['B_to_A'])), 4)
print(json.dumps(res, ensure_ascii=False))
'''
out = T / 'v20/hn_r1/groupsplit_control_remote_run.py'
out.write_text(body.replace('json.loads(SPEC_JSON)', 'json.loads(' + repr(json.dumps(spec)) + ')'), encoding='utf-8')
print(out)
