# 本機：目視「精修有沒有保住標記」用的圖——兩區、同一批圖同一位置：上區＝精修前、下區＝精修後。
# 輸入：gan_labelcheck_ctrl_remote.py 印出的 npz（before、after、kind、p_before、p_after、flipped）。
# 每張標種類與編號；下區另標裁判（2f 三個權重平均）的熱點機率，裁判說「翻了」的用紅字。
# 用法：python gan_prepost_sheet.py <npz> <輸出 png> <標題>
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

npz, outp, title = sys.argv[1], sys.argv[2], sys.argv[3]
d = np.load(npz)
B, A, K = d['before'], d['after'], [str(k) for k in d['kind']]
PB, PA, FL = d['p_before'], d['p_after'], d['flipped']
NAME = {'pos_V1': '框住型熱點', 'pos_V2': '影子型熱點', 'pos_cells': '成群亮格熱點', 'pos_substring': '長條熱點', 'real_hot': '訓練集真熱點',
        'neg_V1': '負例：原板', 'neg_V2': '負例：只有暗帶', 'neg_blob': '負例：圓團', 'neg_streak': '負例：短條', 'real_normal': '訓練集真正常'}
FONT = '/System/Library/Fonts/STHeiti Medium.ttc'
f_big, f_mid, f_s = ImageFont.truetype(FONT, 34), ImageFont.truetype(FONT, 24), ImageFont.truetype(FONT, 17)
cols, tw, th, pad = 8, 160, 256, 14
n = len(B); rows = (n + cols - 1) // cols
cnt = {}
labels = []
for k in K:
    cnt[k] = cnt.get(k, 0) + 1; labels.append(f'{NAME.get(k, k)} {cnt[k]}')


def grid(arr, sub):
    img = Image.new('RGB', (pad + cols * (tw + pad), rows * (th + 48)), 'white'); dr = ImageDraw.Draw(img)
    for i in range(n):
        r, c = divmod(i, cols); x = pad + c * (tw + pad); y = r * (th + 48)
        img.paste(Image.fromarray(arr[i]).convert('RGB').resize((tw, th), Image.NEAREST), (x, y))
        dr.text((x, y + th + 2), labels[i], fill='black', font=f_s)
        if sub:
            red = bool(FL[i])
            dr.text((x, y + th + 22), ('裁判：翻了 ' if red else '裁判：沒翻 ') + f'判熱 {PA[i]:.2f}', fill=(200, 0, 0) if red else (90, 90, 90), font=f_s)
        else:
            dr.text((x, y + th + 22), f'判熱 {PB[i]:.2f}', fill=(90, 90, 90), font=f_s)
    return img


top, bot = grid(B, False), grid(A, True)
W = top.width; H = 150 + top.height + 70 + bot.height + 20
sheet = Image.new('RGB', (W, H), 'white'); dr = ImageDraw.Draw(sheet)
dr.text((pad, 15), title, fill='black', font=f_big)
dr.text((pad, 70), '每一列兩種：前 5 列是熱點（要保住熱點），後 5 列是正常（不能被畫出熱點）。每種 4 張，挑了裁判說「翻了」的 2 張和沒翻的 2 張。', fill=(60, 60, 60), font=f_s)
dr.text((pad, 105), '上區：精修前（我們原本合成／訓練集的圖）', fill=(0, 70, 160), font=f_mid)
sheet.paste(top, (0, 150))
y2 = 150 + top.height + 15
dr.text((pad, y2), '下區：精修後（同一張圖、同一位置）', fill=(170, 40, 0), font=f_mid)
sheet.paste(bot, (0, y2 + 55))
sheet.save(outp); print('ok', outp)
