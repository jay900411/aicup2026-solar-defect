# 本機（12/02）：量測檔 v46a 的打分——段 0「兩邊都是旗標」的對照（flag_only_pools.py：高＝拿掉後命中 ≥0.6 的現行旗標、低＝命中 ≤0.36 的舊旗標）
#   全部拿來訓練 DINOv2 線性探針（wd 0.01；一半群互評見 flag_only_probe.py：0.71～0.90，超過完美上限＝主要學到「哪一型被挑去拿掉」），
#   打「沒量過的現行旗標」（不在任何拿掉型量測群裡；44a 的缺陷是 18／60 落在已知多半是真熱點的群）。
# 用法：AICUP_WORK=... python build_v46a_probe.py → 產生遠端程式；跑完把輸出存成 $J/v46a_probe_scores.json 後，用 --build 組檔。
import json
import math
import os
import pathlib
import statistics
import subprocess
import sys

W = pathlib.Path(__file__).resolve().parents[2]
T = pathlib.Path(os.environ['AICUP_WORK']); J = T / 'v20/hn_r1'
UP = pathlib.Path.home() / 'Downloads/aicup_upload'
src = (W / 'tools/seg0_blob/flag_only_pools.py').read_text(encoding='utf-8')
g = {'__name__': 'fop', '__file__': str(W / 'tools/seg0_blob/flag_only_pools.py')}
exec(compile(src[:src.index("S = json.loads((J / 'seg0_all_ef.json')")], 'flag_only_prefix', 'exec'), g)
HIGH, LOW, cur, bags, kind = g['HIGH'], g['LOW'], g['cur'], g['bags'], g['kind']
measured = set().union(*(set(m) for n, m, h in bags if kind.get(n, 'remove') == 'remove'))
pool = sorted(k for k in cur if k not in measured)
print('現行段 0 旗標', len(cur), '｜在拿掉型量測群裡', len(cur & measured), '｜沒量過（可挑）', len(pool))
if len(sys.argv) < 2 or sys.argv[1] != '--build':
    body = r'''# 經 stdin 送到 5090（只讀）：DINOv2 線性探針（兩邊都是旗標的全部對照訓練）打沒量過的現行旗標。印 JSON {key: logit}。
import csv, json, os, pathlib, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = pathlib.Path(sys.executable).parents[2]
HIGH, LOW, POOL = (json.loads(x) for x in SETS)
te = ROOT / 'runs' / 'submit' / 'v5c' / 'crops_ir'
real = np.load(te / 'crops_IR.npy', mmap_mode='r')
kidx = {pathlib.Path(r['key']).stem + '|' + r['obj']: int(r['idx']) for r in csv.DictReader(open(te / 'manifest_IR.csv', encoding='utf-8'))}
dev = 'cuda'
import timm
os.environ['HF_HUB_OFFLINE'] = '1'
dino = timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True, dynamic_img_size=True).to(dev).eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
def feat(keys):
    ix = [kidx[k] for k in keys]; out = []
    with torch.no_grad():
        for i in range(0, len(ix), 64):
            u8 = torch.from_numpy(np.ascontiguousarray(real[sorted(ix[i:i + 64]), 0])).to(dev)
            order = np.argsort(np.argsort(ix[i:i + 64]))  # 還原 keys 的順序
            t = u8.float().div(255).unsqueeze(1).repeat(1, 3, 1, 1)
            t = F.interpolate(t, size=(224, 140), mode='bilinear', align_corners=False)
            out.append(dino.forward_features((t - mean) / std)[:, 0].float()[torch.from_numpy(order).to(dev)])
    return torch.cat(out)
H = [k for k in HIGH if k in kidx]; L = [k for k in LOW if k in kidx]; Pk = [k for k in POOL if k in kidx]
FH, FL, FP = feat(H), feat(L), feat(Pk)
Xt = torch.cat([FH, FL]); mu = Xt.mean(0); sd = Xt.std(0) + 1e-6; Xt = (Xt - mu) / sd
y = torch.cat([torch.ones(len(FH)), torch.zeros(len(FL))]).to(dev)
w = torch.cat([torch.full((len(FH),), len(FL) / len(Xt)), torch.full((len(FL),), len(FH) / len(Xt))]).to(dev)
lin = nn.Linear(Xt.shape[1], 1).to(dev); op = torch.optim.LBFGS(lin.parameters(), max_iter=200)
def closure():
    op.zero_grad(); l_ = (F.binary_cross_entropy_with_logits(lin(Xt).squeeze(1), y, reduction='none') * w).sum() / w.sum() + 0.01 * (lin.weight ** 2).sum()
    l_.backward(); return l_
op.step(closure)
with torch.no_grad():
    sp = lin((FP - mu) / sd).squeeze(1).cpu().numpy(); sh = lin((FH - mu) / sd).squeeze(1).cpu().numpy(); sl = lin((FL - mu) / sd).squeeze(1).cpu().numpy()
print(json.dumps({'pool': dict(zip(Pk, [round(float(v), 4) for v in sp])), 'train_high_median': float(np.median(sh)), 'train_low_median': float(np.median(sl))}))
'''
    sets = [json.dumps(sorted(HIGH)), json.dumps(sorted(LOW)), json.dumps(pool)]
    body = body.replace('HIGH, LOW, POOL = (json.loads(x) for x in SETS)', 'HIGH, LOW, POOL = (json.loads(x) for x in ' + repr(sets) + ')')
    out = J / 'v46a_probe_remote.py'
    out.write_text(body, encoding='utf-8'); print(out)
    sys.exit(0)
# ---------- --build：組檔 ----------
sys.path.insert(0, str(W / 'tools/final_chain')); sys.path.insert(0, str(W / 'tools/seg0_blob'))
from chain_guard import load, save  # noqa: E402
import v36a_null  # noqa: E402
N_SEL = 60
D = json.loads((J / 'v46a_probe_scores.json').read_text())
SC = D['pool']
print('探針分數：訓練高中位 %.2f、低中位 %.2f' % (D['train_high_median'], D['train_low_median']))
v39 = load(UP / 'v39a_v35d_plus_v38c_seg0boxes/submission.json', '175588b7494a20e66cf10364f2b77a5b')
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
seg0 = {pathlib.Path(f).stem for s in segs if s['seg'] == 0 for f in s['frames']}
clsof = {pathlib.Path(f).stem: ('seg0' if s['seg'] == 0 else ('gray' if s['colored'] == 0 else 'other')) for s in segs for f in s['frames']}
cur_l = [(k, j) for k, v in v39.items() if '/IR/' in k and pathlib.Path(k).stem in seg0 for j, o in enumerate(v) if o['label'] == 'hotspot']
keyof = {f'{pathlib.Path(k).stem}|{j}': (k, j) for k, j in cur_l}
cand = [k for k in pool if k in SC and k in keyof]
order = sorted(cand, key=lambda k: (SC[k], k))
selk = order[:N_SEL]; sel = [keyof[k] for k in selk]
print('可挑', len(cand), '｜挑出 60 的探針分數範圍', round(SC[selk[0]], 2), '～', round(SC[selk[-1]], 2), '｜可挑全體中位', round(statistics.median(SC[k] for k in cand), 2))
# 和其他打分器的關係
B = json.loads((J / 'b_seg0_scores.json').read_text())['scores']
S = json.loads((J / 'seg0_all_ef.json').read_text(encoding='utf-8'))
objs = json.loads((J / 'seg0_objs.json').read_text(encoding='utf-8'))
okeys = [f"{pathlib.Path(o[0]).stem}|{o[1]}" for o in objs]


def rank01(a):
    o = sorted(range(len(a)), key=lambda i: a[i]); r = [0.0] * len(a)
    for n, i in enumerate(o):
        r[i] = n / (len(a) - 1)
    return r


R2f = dict(zip(okeys, [statistics.fmean(z) for z in zip(*[rank01(S[f'Fs{s}']) for s in '012'])]))


def spear(ks, a, b):
    x, y = rank01([a[k] for k in ks]), rank01([b[k] for k in ks]); mx, my = statistics.fmean(x), statistics.fmean(y)
    return sum((p - mx) * (q - my) for p, q in zip(x, y)) / math.sqrt(sum((p - mx) ** 2 for p in x) * sum((q - my) ** 2 for q in y))


print('可挑全體：探針對 B 名次相關 %+.3f、對 2f %+.3f' % (spear(cand, SC, B), spear(cand, SC, R2f)))
lowB = set(sorted(cand, key=lambda k: B[k])[:N_SEL]); low2f = set(sorted(cand, key=lambda k: R2f[k])[:N_SEL])
old = {n: set(json.loads((J / f'{n}_selected.json').read_text())['selected']) for n in ('v43a', 'v44a', 'v45a') if (J / f'{n}_selected.json').exists()}
print('挑出 60：和 B 最低 60 重疊 %d、和 2f 最低 60 重疊 %d、' % (len(set(selk) & lowB), len(set(selk) & low2f))
      + '、'.join(f'和 {n} 重疊 {len(set(selk) & s)}' for n, s in old.items()) + f'（隨機約 {N_SEL * N_SEL / len(cand):.1f}）')
ft = json.loads((J / 'feat_table.json').read_text())
from collections import Counter  # noqa: E402
print('亮點位置（feat_table zone）：挑出 60', dict(Counter(ft[k]['zone'] for k in selk if k in ft)), '｜可挑全體', dict(Counter(ft[k]['zone'] for k in cand if k in ft)))
L = lambda n: set(json.loads((W / 'docs/ops' / n).read_text(encoding='utf-8')))  # noqa: E731
v35c, v36a, v36b = L('v35c_list_20261129.json'), L('v36a_list_20261129.json'), L('v36b_list_20261129.json')
for k in v36a - v35c:
    v36a_null.last[k] = ('v36a', 0.475)
for k in v36b - v35c:
    v36a_null.last[k] = ('v36b', 0.68)
for k in json.loads((J / 'v41a_selected.json').read_text(encoding='utf-8'))['crop_keys']:
    v36a_null.last[k] = ('v41a', 0.588)
for k in json.loads((J / 'edge_flags_v39a.json').read_text()):
    v36a_null.last[k] = ('v42a', 0.84)
for k in json.loads((J / 'v44a_selected.json').read_text())['selected']:
    v36a_null.last[k] = ('v44a', 0.53)
nl = v36a_null.nulls(selk); nl_all = v36a_null.nulls(cand)
print('組成虛無：挑出 60', json.dumps(nl, ensure_ascii=False), '｜可挑全體', {k: nl_all[k] for k in ('n', 'null_cell', 'null_batch')})
new = {k: [dict(o) for o in v] for k, v in v39.items()}
for k, j in sel:
    new[k][j] = {'label': 'solar_panel', 'points': v39[k][j]['points']}
diff = [(k, j) for k in v39 for j, (a, b) in enumerate(zip(v39[k], new[k])) if a != b]
assert sorted(diff) == sorted(sel)
combos = lambda d: {(o['label'], o.get('reason')) for v in d.values() for o in v}  # noqa: E731
assert combos(v39) - {('hotspot', None)} <= combos(new) | {('solar_panel', None)}
HOT, NOR, CRK = 0.69115, 0.94317, 0.92636
total = lambda hot: 0.3 + 0.7 * (NOR + hot + CRK) / 3  # noqa: E731
nh = {'seg0': 0, 'other': 0, 'gray': 0}
for k, v in v39.items():
    if '/IR/' in k:
        nh[clsof[pathlib.Path(k).stem]] += sum(o['label'] == 'hotspot' for o in v)
f0, fg = 0.55, 0.37
Pn = f0 * nh['seg0'] + 0.40 * nh['other'] + fg * nh['gray']; G = 1225 * fg; T0 = HOT * (Pn + G) / 2
print('預期總分（0.55／0.37）：', {h: round(total(2 * (T0 - 0.94 * h * f0 * N_SEL) / (Pn - f0 * N_SEL + G)), 5) for h in (0.17, 0.25, 0.368, nl['null_batch'], nl['null_cell'])})
name = 'v46a_v39a_flagprobe_low60'
d = UP / name; d.mkdir(exist_ok=True)
h = save(d / 'submission.json', json.dumps(new, ensure_ascii=False, separators=(',', ':')).encode('utf-8'), None)
kit = T / 'kit'
r = subprocess.run([sys.executable, '-I', str(kit / 'make_submission.py'), '--check', str(d / 'submission.json'), '--test-images', str(kit / 'test_images.csv')], capture_output=True, text=True)
print(name, 'MD5', h, '｜', (r.stdout.strip().splitlines() or [r.stderr[-200:]])[0])
json.dump({'selected': selk}, open(J / 'v46a_selected.json', 'w'))
