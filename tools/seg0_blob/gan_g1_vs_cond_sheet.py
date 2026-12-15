# 本機（12/01）：同一批圖、同一位置比「第一階段 g1」和「第二階段某組」的輸出，查第二階段和先前目視評為不錯的 g1 是不是同一版、差在哪。
#   之前兩張對照圖抽的是不同的圖，沒辦法直接比。gan_refine_cond.py 存的 samples.npz 裡，stage1＝同一批輸入經 g1 精修、after＝經第二階段精修。
#   兩區：上＝g1（目視評為不錯的那版）、下＝第二階段，每張標種類與編號，下區另標這張和上區平均差幾階灰階。
# 用法：python gan_g1_vs_cond_sheet.py <samples.npz> <輸出 png> <下區名稱>
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

npz, outp, name = sys.argv[1], sys.argv[2], sys.argv[3]
d = np.load(npz)
S1, S2, K = d['stage1'], d['after'], [str(k) for k in d['kind']]
NAME = {'condhot_synth': '合成熱點', 'condhot_real': '訓練熱點', 'condneg_synth': '合成負例', 'condneg_real': '訓練正常'}
cnt, labels = {}, []
for k in K:
    cnt[k] = cnt.get(k, 0) + 1; labels.append(f'{NAME.get(k, k)} {cnt[k]}')
FONT = '/System/Library/Fonts/STHeiti Medium.ttc'
f_big, f_mid, f_s = ImageFont.truetype(FONT, 34), ImageFont.truetype(FONT, 24), ImageFont.truetype(FONT, 17)
cols, tw, th, pad = 12, 150, 240, 12
n = len(S1); rows = (n + cols - 1) // cols


def grid(arr, sub):
    img = Image.new('RGB', (pad + cols * (tw + pad), rows * (th + 48)), 'white'); dr = ImageDraw.Draw(img)
    for i in range(n):
        r, c = divmod(i, cols); x = pad + c * (tw + pad); y = r * (th + 48)
        img.paste(Image.fromarray(arr[i]).convert('RGB').resize((tw, th), Image.NEAREST), (x, y))
        dr.text((x, y + th + 2), labels[i], fill='black', font=f_s)
        if sub:
            dr.text((x, y + th + 22), f'和上區差 {np.abs(S2[i].astype(int) - S1[i].astype(int)).mean():.0f} 階', fill=(90, 90, 90), font=f_s)
    return img


top, bot = grid(S1, False), grid(S2, True)
W = top.width; H = 120 + 50 + top.height + 70 + bot.height + 10
sheet = Image.new('RGB', (W, H), 'white'); dr = ImageDraw.Draw(sheet)
dr.text((pad, 15), '同一批圖、同一位置：上次你說「做得不錯」的版本（上）對這次的版本（下）', fill='black', font=f_big)
dr.text((pad, 70), '前 18 張是熱點（合成熱點 14＋訓練熱點 4），後 18 張是正常（合成負例 14＋訓練正常 4）。', fill=(60, 60, 60), font=f_s)
dr.text((pad, 120), '上區：第一階段 g1（熱點和正常用同一個產生器、只看像不像段 0）', fill=(0, 70, 160), font=f_mid)
sheet.paste(top, (0, 170))
y2 = 170 + top.height + 15
dr.text((pad, y2), f'下區：{name}', fill=(170, 40, 0), font=f_mid)
sheet.paste(bot, (0, y2 + 55))
sheet.save(outp)
dh = np.abs(S2[:18].astype(int) - S1[:18].astype(int)).mean(); dn = np.abs(S2[18:].astype(int) - S1[18:].astype(int)).mean()
print('ok', outp, f'熱點平均差 {dh:.1f} 階、正常平均差 {dn:.1f} 階')
