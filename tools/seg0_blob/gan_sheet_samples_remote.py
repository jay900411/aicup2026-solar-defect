# 經 stdin 送到 5090（只讀）：目視用的對照樣本——用挑中的產生器（或指定的設定）精修一批合成切片，配上真實段 0 切片。
#   真實：判別器沒看過的評估影格（gan_refine_2f.py 同一個亂數種子切出的 20%）裡，18 個一般模組＋18 個現行熱點旗標（v39a；我們的預測，不是答案）。
#   精修後：18 個合成熱點正例、9 個合成負例、9 個訓練集真實切片（段 0 尺度），全部是產生器的輸出。
# 印出 base64 的 npz（real, real_kind, after, before, kind），本機用 gan_sheet.py 畫圖。檔頭 CFG、FLAGS 由本機替換。
import base64, csv, io, json, pathlib, sys
import numpy as np, torch
CFG = '__CFG__'
FLAGS = set(json.loads(r"""__FLAGS__"""))
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
m = json.loads((A / 'gan2f' / CFG / 'metrics.json').read_text(encoding='utf-8'))['cfg']
src = (REL / 'gan_refine_2f.py').read_text(encoding='utf-8')
ns = {}
exec('import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n' + src[src.index('class ResBlock'):src.index('def d_net')], ns)
G = ns['Gen'](m['ngf'], m['nb']).cuda(); G.load_state_dict(torch.load(A / 'gan2f' / CFG / 'G_ema.pt', map_location='cuda')); G.eval()
SEG0 = set(json.loads((REL / 'seg0_frames.json').read_text(encoding='utf-8')))
te = ROOT / 'runs' / 'submit' / 'v5c' / 'crops_ir'
real = np.load(te / 'crops_IR.npy', mmap_mode='r')
rr = [r for r in csv.DictReader(open(te / 'manifest_IR.csv', encoding='utf-8')) if pathlib.Path(r['key']).stem in SEG0]
frames = sorted({pathlib.Path(r['key']).stem for r in rr})
hold = set(np.random.default_rng(12345).choice(frames, size=max(1, len(frames) // 5), replace=False).tolist())  # 同 gan_refine_2f.py
H = [r for r in rr if pathlib.Path(r['key']).stem in hold]
rng = np.random.default_rng(21)
fl = [r for r in H if pathlib.Path(r['key']).stem + '|' + r['obj'] in FLAGS]
nf = [r for r in H if pathlib.Path(r['key']).stem + '|' + r['obj'] not in FLAGS]
pick_r = [nf[i] for i in rng.choice(len(nf), 18, replace=False)] + [fl[i] for i in rng.choice(len(fl), min(18, len(fl)), replace=False)]
R = np.stack([np.asarray(real[int(r['idx']), 0]) for r in pick_r]); rk = ['一般'] * 18 + ['旗標'] * (len(pick_r) - 18)
sim = np.load(A / 'merged2f_s61' / 'crops_IR.npy', mmap_mode='r')
sr = list(csv.DictReader(open(A / 'merged2f_s61' / 'manifest_IR.csv', encoding='utf-8')))
syn = np.array([r['key'].startswith('synth') for r in sr]); hot = np.array([r['label'] == 'hotspot' for r in sr])
idx = np.concatenate([rng.choice(np.where(syn & hot)[0], 18, replace=False), rng.choice(np.where(syn & ~hot)[0], 9, replace=False),
                      rng.choice(np.where(~syn)[0], 9, replace=False)])
B = np.stack([np.asarray(sim[int(i), 0]) for i in idx])
with torch.no_grad():
    x8 = torch.from_numpy(B).cuda(); x = (x8.float() / 127.5 - 1.0).unsqueeze(1); y = G(x); y = torch.where((x8 <= 8).unsqueeze(1), x, y)
    Aft = ((y.squeeze(1) + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
kind = ['hot'] * 18 + ['neg'] * 9 + ['realtrain'] * 9
bio = io.BytesIO()
np.savez_compressed(bio, real=R, real_kind=np.array(rk), after=Aft, before=B, kind=np.array(kind))
print(base64.b64encode(bio.getvalue()).decode())
