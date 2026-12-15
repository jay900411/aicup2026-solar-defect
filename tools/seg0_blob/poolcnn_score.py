# 本機（12/01）：產生遠端程式 poolcnn_score_remote_run.py——用「熱點堆對亮正常堆」訓練的小分類器（和跨群檢驗同一個、同設定），
#   這次用全部熱點堆（229）對全部亮正常堆（1,373）訓練五個種子，對段 0 全部模組打分（logit）。
# 依據：跨群檢驗（groupsplit_control.py，c243d24 先登記）平均 AUC 0.699，B→A 三種子 0.707／0.711／0.714。
# 另把 17 個「中間命中（0.35～0.6）」的群——沒拿來訓練——當獨立的群層級對照：各群平均分數和實測命中的等級相關（只報）。
import json
import os
import pathlib

W = pathlib.Path(__file__).resolve().parents[2]
T = pathlib.Path(os.environ['AICUP_WORK'])
P = json.loads((T / 'v20/hn_r1/gan_pools.json').read_text())
hot = P['hot_tr'] + P['hot_ho']; low = P['low_tr'] + P['low_ho']
body = (W / 'tools/seg0_blob/transfer_control_remote.py').read_text(encoding='utf-8')
body = body[:body.index("RH, RL, RN, EH, EL, EN")]
body += r'''
HOT, LOW = json.loads(HOT_JSON), json.loads(LOW_JSON)
def pk(keys):
    ix = [kidx[k] for k in keys if k in kidx]
    return torch.from_numpy(np.ascontiguousarray(real[sorted(ix), 0])).to(dev)
def to_t(u8):
    return (u8.float() / 127.5 - 1.0).unsqueeze(1)
SEG0 = set(json.loads((REL / 'seg0_frames.json').read_text(encoding='utf-8')))
allk = [k for k in kidx if k.split('|')[0] in SEG0]
order = sorted(range(len(allk)), key=lambda i: kidx[allk[i]])
allk = [allk[i] for i in order]
XA = torch.from_numpy(np.ascontiguousarray(real[[kidx[k] for k in allk], 0])).to(dev)
Ph, Nl = pk(HOT), pk(LOW)
scores = []
for seed in range(5):
    torch.manual_seed(seed)
    Pp = Ph[torch.randint(0, len(Ph), (len(Nl),), device=dev)]
    X = torch.cat([Pp, Nl]); y = torch.cat([torch.ones(len(Pp)), torch.zeros(len(Nl))]).to(dev)
    net = nn.Sequential(nn.Conv2d(1, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 1)).to(dev)
    op = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(12):
        perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(X), 128):
            b = perm[i:i + 128]; l_ = F.binary_cross_entropy_with_logits(net(to_t(X[b])).squeeze(1), y[b]); op.zero_grad(); l_.backward(); op.step()
    with torch.no_grad():
        scores.append(torch.cat([net(to_t(XA[i:i + 2048])).squeeze(1) for i in range(0, len(XA), 2048)]).cpu().numpy())
S = np.array(scores)
print(json.dumps({'keys': allk, 'scores': [[round(float(v), 4) for v in col] for col in S.T]}))
'''
body = body.replace('json.loads(HOT_JSON)', 'json.loads(' + repr(json.dumps(hot)) + ')').replace('json.loads(LOW_JSON)', 'json.loads(' + repr(json.dumps(low)) + ')')
out = T / 'v20/hn_r1/poolcnn_score_remote_run.py'
out.write_text(body, encoding='utf-8')
print(out, len(hot), len(low))
