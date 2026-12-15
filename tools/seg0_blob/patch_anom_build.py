# 本機：產生遠端程式 patch_anom_remote.py（嵌入段 0 影格清單），經 stdin 送到 5090 只讀執行。
# 目的（12/01，先前列為沒試過的方法：局部補丁異常偵測，AnomalyDINO 式）：只用目標域自己的統計，不學訓練集標註，
#   看能不能在段 0 熱點旗標裡分出「標註者會標」與「不會標」——對準採用的熱點定義：一片模組裡某幾格比同一片其他地方熱。
# 方法：DINOv2 ViT-B/14（timm vit_base_patch14_dinov2.lvd142m）模組切片（第 0 通道，128×80 放大到 224×140）的補丁特徵，
#   隨機投影到 128 維、單位化；記憶庫＝同航次全部模組補丁隨機抽 30 萬；補丁分數＝到記憶庫第 10 近鄰的餘弦距離
#   （k＞同一片板子在多張影格重複的次數）；模組分數＝前 3 高補丁平均。
# 登記門檻（寫在執行前，這個檔先提交再跑）：
#   第一關（正對照）：訓練集 G02 同航次內，熱點對正常的 AUC ≥0.70，且比 manifest 的 rel_p95 高 ≥0.03；不過就結案、不算第二關的結論。
#   第二關（和現有打分器不同，11/1x 定下的目標域方法條件）：段 0 現行旗標上，和 B 分數的等級相關 |ρ|≤0.5，
#     且最低 60 個和 B 最低 60 個重疊 ≤50%（本機另算）。兩關都過才組登記好的量測檔。
import json
import pathlib
import sys

W = pathlib.Path(__file__).resolve().parents[2]
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
seg0 = sorted(pathlib.Path(f).stem for s in segs if s['seg'] == 0 for f in s['frames'])
body = r'''
import csv, json, os, pathlib, sys, time, collections
import numpy as np, torch, torch.nn.functional as F
ROOT = pathlib.Path(sys.executable).parents[2]
os.environ.setdefault('HF_HOME', str(ROOT / 'cache' / 'hf'))
import timm
t0 = time.time(); dev = 'cuda'
try:
    os.environ['HF_HUB_OFFLINE'] = '1'
    model = timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True, dynamic_img_size=True)
    src = 'offline'
except Exception as e:
    os.environ['HF_HUB_OFFLINE'] = '0'
    model = timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True, dynamic_img_size=True)
    src = 'online: ' + repr(e)[:80]
model = model.to(dev).eval()
print('model', src, round(time.time() - t0, 1), file=sys.stderr)
g = torch.Generator().manual_seed(0)
P = F.normalize(torch.randn(768, 128, generator=g), dim=0).to(dev)
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def feats(X):
    out = []
    for i in range(0, len(X), 256):
        t = torch.from_numpy(np.ascontiguousarray(X[i:i + 256])).to(dev).float().div(255).unsqueeze(1).repeat(1, 3, 1, 1)
        t = F.interpolate(t, size=(224, 140), mode='bilinear', align_corners=False)
        t = (t - mean) / std
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            f = model.forward_features(t)
        f = F.normalize(f[:, model.num_prefix_tokens:, :].float(), dim=-1) @ P
        out.append(F.normalize(f, dim=-1).half())
    return torch.cat(out)          # [n, 160, 128]


def scores(Fq, Fbank, k=10, nbank=300000):
    flat = Fbank.reshape(-1, Fbank.shape[-1])
    idx = torch.randperm(flat.shape[0], generator=g)[:nbank].to(dev)
    Mt = flat[idx].float().T.contiguous()
    q = Fq.reshape(-1, Fq.shape[-1]); res = torch.empty(q.shape[0], device=dev)
    for i in range(0, q.shape[0], 2048):
        d = 1 - (q[i:i + 2048].float() @ Mt)
        res[i:i + 2048] = torch.topk(d, k, dim=1, largest=False).values[:, -1]
    s = res.view(Fq.shape[0], -1)
    return torch.topk(s, 3, dim=1).values.mean(1).cpu().numpy()


def auc(pos, neg):
    pos = np.asarray(pos); neg = np.asarray(neg)
    allv = np.concatenate([pos, neg]); r = allv.argsort().argsort().astype(float) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


out = {'model_src': src}
# 第一關：訓練集同航次
tr = ROOT / 'data/derived/crops_rect'
A = np.load(tr / 'crops_IR.npy', mmap_mode='r')
rows = list(csv.DictReader(open(tr / 'manifest_IR.csv', encoding='utf-8')))
seen = set(); byg = collections.defaultdict(list)
for r in rows:
    key = (r['key'], r['obj'])
    if key in seen:
        continue
    seen.add(key); byg[r['group']].append(r)
out['train'] = {}
for grp in ('G02', 'G03', 'G04', 'G01'):
    R = byg.get(grp, [])
    pos = [r for r in R if r['label'] == 'hotspot']
    if len(pos) < 5:
        continue
    idx = np.array([int(r['idx']) for r in R])
    X = np.asarray(A[np.sort(idx), 0]); order = np.argsort(np.argsort(idx)); X = X[order]
    Fa = feats(X)
    s = scores(Fa, Fa)
    lab = np.array([r['label'] == 'hotspot' for r in R])
    rel = np.array([float(r['rel_p95'] or 0) for r in R]); intra = np.array([float(r['intra_max'] or 0) for r in R])
    out['train'][grp] = {'n': len(R), 'pos': int(lab.sum()), 'auc_patch': round(auc(s[lab], s[~lab]), 3),
                         'auc_rel_p95': round(auc(rel[lab], rel[~lab]), 3), 'auc_intra_max': round(auc(intra[lab], intra[~lab]), 3)}
    print(grp, out['train'][grp], round(time.time() - t0, 1), file=sys.stderr)
    del Fa; torch.cuda.empty_cache()
# 段 0：全部模組
SEG0 = set(json.loads(SEG0_JSON))
te = ROOT / 'runs/submit/v5c/crops_ir'
B = np.load(te / 'crops_IR.npy', mmap_mode='r')
R0 = [r for r in csv.DictReader(open(te / 'manifest_IR.csv', encoding='utf-8')) if pathlib.Path(r['key']).stem in SEG0]
idx = np.array([int(r['idx']) for r in R0])
X = np.asarray(B[np.sort(idx), 0]); order = np.argsort(np.argsort(idx)); X = X[order]
Fs = feats(X); s0 = scores(Fs, Fs)
out['seg0'] = {pathlib.Path(r['key']).stem + '|' + r['obj']: [round(float(v), 5), r['quad']] for r, v in zip(R0, s0)}
out['seg0_n'] = len(R0)
print('seg0', len(R0), round(time.time() - t0, 1), file=sys.stderr)
print(json.dumps(out, ensure_ascii=False))
'''
src = '# 遠端只讀：段 0 補丁異常（自動產生，勿手改；登記門檻見 tools/seg0_blob/patch_anom_build.py）\nSEG0_JSON = ' + repr(json.dumps(seg0)) + '\n' + body
dst = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path('patch_anom_remote.py')
dst.write_text(src, encoding='utf-8')
print(dst, len(seg0), 'seg0 frames')
