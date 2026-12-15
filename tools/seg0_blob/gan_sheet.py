# 本機（12/01）：產生器成品的目視對照圖。用法：python gan_sheet.py <samples.npz> <輸出 png 前綴> <標題文字>
# 目視用的那張只分兩區：上＝真實段 0（評估保留影格、判別器沒看過），下＝最終精修後的合成圖。
# 另出一張「診斷」：同一批合成切片的精修前／精修後／差異（放大 3 倍），檔名標「診斷」。
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

npz, prefix, title = sys.argv[1], sys.argv[2], sys.argv[3]
d = np.load(npz)
real, before, after, kind = d['real'], d['before'], d['after'], [str(k) for k in d['kind']]
FONT = '/System/Library/Fonts/STHeiti Medium.ttc'
f_big = ImageFont.truetype(FONT, 34); f_mid = ImageFont.truetype(FONT, 24); f_small = ImageFont.truetype(FONT, 18)
SC = 2  # 切片放大倍數（128×80 → 256×160）
cw, ch, gap = 80 * SC, 128 * SC, 10


def grid(imgs, labels, cols):
    rows = (len(imgs) + cols - 1) // cols
    g = Image.new('RGB', (cols * (cw + gap) + gap, rows * (ch + 30 + gap) + gap), 'white')
    dr = ImageDraw.Draw(g)
    for i, (im, lb) in enumerate(zip(imgs, labels)):
        r, c = divmod(i, cols)
        x = gap + c * (cw + gap); y = gap + r * (ch + 30 + gap)
        g.paste(Image.fromarray(im).resize((cw, ch), Image.NEAREST).convert('RGB'), (x, y))
        dr.text((x, y + ch + 3), lb, fill='black', font=f_small)
    return g


cols = 12
nr = len(real) if 'real_kind' in d else 24
rk = [str(k) for k in d['real_kind']] if 'real_kind' in d else ['一般'] * nr
COND = len(sys.argv) > 4 and sys.argv[4] == 'cond'  # 第二階段（分類別精修）用另一套說明
top = grid(list(real[:nr]), [('真實' if k == '一般' else '真實' + k) + f' {i + 1}' for i, k in enumerate(rk)], cols)
lab = {'hot': '合成熱點', 'neg': '合成負例', 'realtrain': '訓練切片',
       'condhot_synth': '合成熱點', 'condhot_real': '訓練熱點', 'condneg_synth': '合成負例', 'condneg_real': '訓練正常'}
na = len(after) if 'real_kind' in d else 24
bot = grid(list(after[:na]), [f'{lab.get(k, k)} {i + 1}' for i, k in enumerate(kind[:na])], cols)
W_ = max(top.width, bot.width)
H_ = 80 + 60 + top.height + 60 + bot.height + 20
sheet = Image.new('RGB', (W_, H_), 'white'); dr = ImageDraw.Draw(sheet)
dr.text((20, 20), title, fill='black', font=f_big)
dr.text((20, 90), ('上區：真實段 0 模組（判別器沒看過的板子）。熱點堆＝實測多半被標熱點的群；正常堆＝從沒判熱的；亮的正常堆＝亮、但實測多半沒被標的群' if COND
                   else '上區：真實段 0 模組（判別器沒看過的影格；「真實旗標」＝我們現行判熱點的模組，是預測不是答案）'), fill=(0, 70, 160), font=f_mid)
sheet.paste(top, (0, 140))
y2 = 140 + top.height
dr.text((20, y2 + 15), ('下區：最終精修後的切片——前 18 張要像上面的熱點堆（合成熱點、訓練熱點），後 18 張要像正常堆（合成負例、訓練正常）' if COND
                        else '下區：最終精修後的合成切片（熱點正例、負例、訓練切片；精修器沒看過標註）'), fill=(170, 40, 0), font=f_mid)
sheet.paste(bot, (0, y2 + 60))
sheet.save(prefix + '_對照.png')
# 診斷：精修前／後／差異
diff = np.clip(np.abs(after.astype(int) - before.astype(int)) * 4, 0, 255).astype(np.uint8)
rows_ = []
for name, arr in (('精修前', before), ('精修後', after), ('差異×4', diff)):
    rows_.append((name, grid(list(arr[:na]), [f'{lab.get(k, k)} {i + 1}' for i, k in enumerate(kind[:na])], cols)))
W2 = max(g.width for _, g in rows_); H2 = 80 + sum(60 + g.height for _, g in rows_)
dg = Image.new('RGB', (W2, H2), 'white'); dd = ImageDraw.Draw(dg)
dd.text((20, 20), '診斷（除錯用，不是目視判斷用的那張）：' + title, fill='black', font=f_big)
y = 80
for name, g in rows_:
    dd.text((20, y + 10), name, fill=(80, 80, 80), font=f_mid); dg.paste(g, (0, y + 50)); y += 60 + g.height
dg.save(prefix + '_診斷.png')
print('ok', prefix + '_對照.png', prefix + '_診斷.png')
