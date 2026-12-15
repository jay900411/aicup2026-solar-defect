# 本機（12/01，診斷）：驗內容關卡 B3 的「最亮點位移」這把尺——它取全圖最亮像素（gan_refine_2f.py argmax_xy）。
# 在同一批精修前後的圖上標出精修前最亮點（藍）與精修後最亮點（紅），看位移是不是熱點本身移動，還是最亮點跳到邊框、亮的那一側。
# 輸入：gan_labelcheck_ctrl_remote.py 的樣本 npz（before、after、kind）。用法：python peakshift_view.py <npz> <輸出 png>
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

d = np.load(sys.argv[1]); B, A, K = d['before'], d['after'], [str(k) for k in d['kind']]
FONT = '/System/Library/Fonts/STHeiti Medium.ttc'
f_big, f_s = ImageFont.truetype(FONT, 28), ImageFont.truetype(FONT, 16)
idx = [i for i, k in enumerate(K) if k.startswith('pos') or k == 'real_hot']
cols, tw, th = 10, 160, 256
rows = (len(idx) + cols - 1) // cols
sheet = Image.new('RGB', (20 + cols * 340, 70 + rows * 300), 'white'); dr = ImageDraw.Draw(sheet)
dr.text((20, 15), '診斷（不是目視判斷用的圖）：最亮點位移量尺——藍＝精修前全圖最亮點、紅＝精修後，每對左＝前、右＝後', fill='black', font=f_big)
shifts = []


def mark(img, yx, color):
    y, x = int(yx[0]) * 2, int(yx[1]) * 2
    g = ImageDraw.Draw(img); g.ellipse((x - 7, y - 7, x + 7, y + 7), outline=color, width=3)


for n, i in enumerate(idx):
    r, c = divmod(n, 10 // 2 * 2)
    pb = np.unravel_index(B[i].argmax(), B[i].shape); pa = np.unravel_index(A[i].argmax(), A[i].shape)
    s = float(np.hypot(pb[0] - pa[0], pb[1] - pa[1])); shifts.append(s)
    tb = Image.fromarray(B[i]).convert('RGB').resize((tw, th), Image.NEAREST); ta = Image.fromarray(A[i]).convert('RGB').resize((tw, th), Image.NEAREST)
    mark(tb, pb, (0, 90, 255)); mark(ta, pa, (230, 0, 0))
    x = 20 + (n % 5) * 340; y = 70 + (n // 5) * 300
    sheet.paste(tb, (x, y)); sheet.paste(ta, (x + 165, y))
    dr.text((x, y + th + 4), f'{K[i]} 位移 {s:.0f} px', fill='black', font=f_s)
sheet = sheet.crop((0, 0, 20 + 5 * 340, 70 + ((len(idx) + 4) // 5) * 300))
sheet.save(sys.argv[2]); print('ok', sys.argv[2], '位移中位', np.median(shifts), '個數', len(shifts))
