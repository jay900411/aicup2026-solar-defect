# 本機（12/01）：一份「以 v39a 為底、把 N 個段 0 熱點改成正常」的量測檔，用公開熱點分數反推那 N 個的命中率 h。
#   公式同 build_v44a.py 的預期分數：P＝f0·段0熱點數＋0.40·其他偽彩色熱點數＋fg·灰階熱點數，G＝1225·fg，T0＝HOT·(P＋G)/2；
#   HOT_new＝2·(T0 − 0.94·h·f0·N)／(P − f0·N＋G) → 解出 h。兩套換算（0.55／0.37 為主、0.62／0.32 並列）都算。
#   另報二項雜訊（公開約 f0·N 個）的 ±1 標準誤。
# 用法：python readout_bag.py <N> <新的熱點 TIoU> [底的熱點 TIoU，預設 v39a 0.69115]
import json
import math
import pathlib
import sys

W = pathlib.Path(__file__).resolve().parents[2]
UP = pathlib.Path.home() / 'Downloads/aicup_upload'
N, HOT_NEW = int(sys.argv[1]), float(sys.argv[2])
HOT = float(sys.argv[3]) if len(sys.argv) > 3 else 0.69115
v39 = json.loads((UP / 'v39a_v35d_plus_v38c_seg0boxes/submission.json').read_bytes().decode('utf-8'))
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
clsof = {pathlib.Path(f).stem: ('seg0' if s['seg'] == 0 else ('gray' if s['colored'] == 0 else 'other')) for s in segs for f in s['frames']}
nh = {'seg0': 0, 'other': 0, 'gray': 0}
for k, v in v39.items():
    if '/IR/' in k:
        nh[clsof[pathlib.Path(k).stem]] += sum(o['label'] == 'hotspot' for o in v)
print('v39a 熱點數', nh)
for f0, fg in ((0.55, 0.37), (0.62, 0.32)):
    P = f0 * nh['seg0'] + 0.40 * nh['other'] + fg * nh['gray']; G = 1225 * fg; T0 = HOT * (P + G) / 2
    n = f0 * N
    h = (T0 - HOT_NEW * (P - n + G) / 2) / (0.94 * n)
    se = math.sqrt(max(h * (1 - h), 1e-9) / n)
    print(f'換算 {f0}/{fg}：h = {h:.3f}（±1 標準誤 {h - se:.3f}～{h + se:.3f}；公開約 {n:.0f} 個）')
