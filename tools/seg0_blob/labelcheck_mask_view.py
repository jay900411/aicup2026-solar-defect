# 本機（12/01，診斷）：驗「熱區／對比」量尺量到的是不是熱點本身——同一批精修前後切片疊上三種熱區：
#   紅＝半高法（≥ 中位數＋0.5×(最大−中位數)）；藍＝去背景法（減掉 σ6 高斯模糊的殘差 ≥ 殘差最大值一半）；
#   綠＝局部殘差法（12/01 修訂）：只在內部（非黑、離黑邊與切片邊 ≥4 px）算，背景先把黑區填成內部中位數再模糊，殘差 ≥ 內部局部峰值的一半。
# 前兩種在第一張診斷圖上被大片緩坡（左亮右暗）與模組黑邊主導；第三種要確認標的是熱點。
# 用法：python labelcheck_mask_view.py <samples.npz> <輸出 png>；標題標明「診斷」。
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def gaussian_filter(g, s):  # 可分離高斯（反射補邊），本機沒有 scipy
    r = int(3 * s); k = np.exp(-(np.arange(-r, r + 1) ** 2) / (2 * s * s)); k /= k.sum()
    p = np.pad(g, ((r, r), (r, r)), mode='reflect')
    p = np.apply_along_axis(lambda v: np.convolve(v, k, mode='valid'), 1, p)
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode='valid'), 0, p)


def erode(m, n):
    out = m.copy()
    for _ in range(n):
        p = np.pad(out, 1, constant_values=False)
        out = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return out


MARGIN = 5


def local_hot(g):
    """回傳（熱區遮罩, 局部峰值）。內部＝非黑且離黑區 ≥6 px、離切片四邊 ≥5 px（第二版仍標到模組邊框亮線，12/01 加）；
    殘差＝原圖 − σ6 模糊（黑區先填內部中位數）。"""
    g = g.astype(np.float32); inner = erode(g > 8, 6)
    inner[:MARGIN, :] = False; inner[-MARGIN:, :] = False; inner[:, :MARGIN] = False; inner[:, -MARGIN:] = False
    if inner.sum() < 50:
        return np.zeros_like(inner), 0.0
    f = np.where(g > 8, g, np.median(g[inner])); r = g - gaussian_filter(f, 6)
    pk = float(np.percentile(r[inner], 99.5))
    return (inner & (r >= 0.5 * pk)) if pk > 0 else np.zeros_like(inner), pk


def mask_half(g):
    g = g.astype(np.float32); med = np.median(g); mx = g.max()
    return g >= med + 0.5 * (mx - med)


def mask_res(g):
    g = g.astype(np.float32); r = g - gaussian_filter(g, 6)
    return r >= 0.5 * r.max() if r.max() > 0 else np.zeros_like(g, bool)


def iou(a, b):
    u = (a | b).sum()
    return (a & b).sum() / u if u else 1.0


if __name__ == '__main__':
    d = np.load(sys.argv[1]); B, A, K = d['before'], d['after'], [str(k) for k in d['kind']]
    FONT = '/System/Library/Fonts/STHeiti Medium.ttc'
    f_big = ImageFont.truetype(FONT, 30); f_s = ImageFont.truetype(FONT, 15)

    def tile(g, m1, m3):
        rgb = np.stack([g] * 3, -1).astype(np.float32)
        rgb[m1] = rgb[m1] * 0.6 + np.array([255, 0, 0]) * 0.4    # 半高法＝紅
        rgb[m3] = rgb[m3] * 0.3 + np.array([0, 230, 0]) * 0.7    # 局部殘差法＝綠
        return Image.fromarray(rgb.clip(0, 255).astype(np.uint8)).resize((160, 256), Image.NEAREST)

    n = len(B); cols = 15; rows_needed = (n + cols - 1) // cols
    sheet = Image.new('RGB', (20 + cols * 170, 70 + rows_needed * 600), 'white'); dr = ImageDraw.Draw(sheet)
    dr.text((20, 15), '診斷（不是目視判斷用的圖）：熱區量尺檢查——紅＝半高法、綠＝局部殘差法，每對上＝精修前、下＝精修後', fill='black', font=f_big)
    for i in range(n):
        r, c = divmod(i, cols)
        x = 20 + c * 170; y = 70 + r * 600
        hb, ha = mask_half(B[i]), mask_half(A[i]); (lb, pb), (la, pa) = local_hot(B[i]), local_hot(A[i])
        sheet.paste(tile(B[i], hb, lb), (x, y)); sheet.paste(tile(A[i], ha, la), (x, y + 280))
        dr.text((x, y + 258), f'{K[i]} 峰 {pb:.0f}', fill='black', font=f_s)
        dr.text((x, y + 538), f'峰 {pa:.0f} 比 {pa / max(pb, 3):.2f} 綠IoU {iou(lb, la):.2f}', fill='black', font=f_s)
    sheet.save(sys.argv[2]); print('ok', sys.argv[2])
