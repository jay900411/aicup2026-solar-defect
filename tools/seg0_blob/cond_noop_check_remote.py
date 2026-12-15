# 經 stdin 送到 5090（只讀）：驗「類別輸入通道」是不是被 InstanceNorm 整個抵銷（c5 的結果和沒有類別的 c1 幾乎一樣）。
#   推論：類別通道在整張圖上是常數（+1／−1），第一層卷積後只是每個通道加一個常數，緊接的 InstanceNorm 會減掉每個通道的平均，常數就沒了。
#   檢查：c5 的 G_ema 對同一批 64 張輸入，分別帶 +1、−1，看輸出差多少（0～255 灰階）；另報第一層類別通道的權重大小。
#   正對照：把第一層的類別權重人為放大到和影像權重同量級，差別也應該是 0（若推論對）；負對照：直接在影像通道加常數，差別也應該接近 0（InstanceNorm 同樣抵銷）。
import json, pathlib, sys
import numpy as np, torch
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
dev = 'cuda'
src1 = (REL / 'gan_refine_2f.py').read_text(encoding='utf-8')
ns = {}
exec('import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n' + src1[src1.index('class ResBlock'):src1.index('def d_net')], ns)
m1 = json.loads((A / 'gan2f' / 'g1' / 'metrics.json').read_text(encoding='utf-8'))['cfg']
G = ns['Gen'](m1['ngf'], m1['nb']).to(dev)
c = G.e0[1]; G.e0[1] = torch.nn.Conv2d(2, c.out_channels, c.kernel_size, c.stride, c.padding).to(dev)
G.load_state_dict(torch.load(A / 'gan2f' / 'cond_c5' / 'G_ema.pt', map_location=dev)); G.eval()
sim = np.load(A / 'merged2f_s61' / 'crops_IR.npy', mmap_mode='r')
x8 = torch.from_numpy(np.ascontiguousarray(sim[np.arange(0, 61814, 966)[:64], 0])).to(dev)
x = (x8.float() / 127.5 - 1.0).unsqueeze(1)


def run(lab, xx=None):
    xx = x if xx is None else xx
    with torch.no_grad():
        h, _ = G.feats(torch.cat([xx, torch.full_like(xx, float(lab))], 1))
        y = (xx + torch.tanh(G.dec(h))).clamp(-1, 1)
    return (y + 1) * 127.5


w = G.e0[1].weight
res = {'w_img_absmean': round(float(w[:, 0].abs().mean()), 5), 'w_lab_absmean': round(float(w[:, 1].abs().mean()), 5)}
res['out_diff_plus_minus_maxabs'] = round(float((run(1) - run(-1)).abs().max()), 4)
with torch.no_grad():
    G.e0[1].weight[:, 1] = G.e0[1].weight[:, 0] * 5
res['out_diff_after_boosting_lab_weights'] = round(float((run(1) - run(-1)).abs().max()), 4)
print(json.dumps(res))
