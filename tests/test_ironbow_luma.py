"""亮度反查（11/17）：段 0 偽彩色的色度在邊緣被平均（像影片 4:2:0），最近色反查會對錯溫度階；亮度保留全解析度，
沿色盤單調，可以只用亮度反查。這裡只用合成影像驗證行為，不讀任何資料檔。
需要 numpy／cv2，在 5090 上跑：python -m unittest tests.test_ironbow_luma"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from spkit.data.ironbow import IronbowLUT, fit_palette  # noqa: E402


def _lut():
    # 合成一個 ironbow 形狀的色盤：黑紫→洋紅→紅→橙→黃→白，亮度單調
    t = np.linspace(0, 1, 4000)
    r = np.clip(1.6 * t, 0, 1); g = np.clip(2.2 * t - 0.9, 0, 1); b = np.clip(np.where(t < 0.35, 0.3 + 1.5 * t, 1.2 - 1.6 * t) + np.clip(4 * t - 3.0, 0, 1), 0, 1)
    px = (np.stack([b, g, r], 1) * 255).astype(np.float32)
    pal = fit_palette(px)
    return IronbowLUT(pal, np.arange(256, dtype=np.uint8))


def _scene(h=96, w=128):
    yy, xx = np.mgrid[0:h, 0:w]
    g = (40 + 120 * xx / w).astype(np.float32)
    g[(yy // 12 + xx // 16) % 2 == 0] += 50  # 棋盤格：大量邊緣
    g[40:52, 60:76] = 250  # 熱斑
    return np.clip(g, 20, 252).astype(np.uint8)


def _chroma_down(col, f=4):
    h, w = col.shape[:2]
    y, cr, cb = cv2.split(cv2.cvtColor(col, cv2.COLOR_BGR2YCrCb))
    cr = cv2.resize(cv2.resize(cr, (w // f, h // f), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    cb = cv2.resize(cv2.resize(cb, (w // f, h // f), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2BGR)


class TestLumaInversion(unittest.TestCase):
    def test_matches_nearest_without_distortion(self):
        lut = _lut(); g = _scene()
        col = lut.colorize(g, None)
        a = lut.to_gray(col).astype(int); b = lut.to_gray_luma(col).astype(int)
        self.assertLess(np.abs(a - b).mean(), 1.5)

    def test_more_accurate_under_chroma_subsampling(self):
        lut = _lut(); g = _scene()
        idx_true = lut.gray_to_index[g].astype(int)
        col = _chroma_down(lut.colorize(g, None))
        e_near = np.abs(lut.to_gray(col).astype(int) - idx_true).mean()
        e_luma = np.abs(lut.to_gray_luma(col).astype(int) - idx_true).mean()
        self.assertLess(e_luma, 0.5 * e_near)

    def test_black_maps_to_zero(self):
        lut = _lut()
        img = np.zeros((8, 8, 3), np.uint8)
        self.assertEqual(int(lut.to_gray_luma(img).max()), 0)

    def test_mode_switch_dispatches(self):
        lut = _lut(); col = _chroma_down(lut.colorize(_scene(), None))
        lut.mode = "luma"
        self.assertTrue(np.array_equal(lut.to_gray(col), lut.to_gray_luma(col)))


if __name__ == "__main__":
    unittest.main()
