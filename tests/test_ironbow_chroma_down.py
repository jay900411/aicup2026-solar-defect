"""上色的色度降解析度（11/17）：真實段 0 偽彩色約 20% 像素偏離色盤、集中在邊緣，最接近「色度被降解析度、亮度保留」。
成像模擬要能重現這種失真。只用合成影像，不讀任何資料檔。需要 numpy／cv2，在 5090 上跑：python -m unittest tests.test_ironbow_chroma_down"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from spkit.data.ironbow import IronbowLUT, fit_palette  # noqa: E402


def _lut():
    t = np.linspace(0, 1, 4000)
    r = np.clip(1.6 * t, 0, 1); g = np.clip(2.2 * t - 0.9, 0, 1); b = np.clip(np.where(t < 0.35, 0.3 + 1.5 * t, 1.2 - 1.6 * t) + np.clip(4 * t - 3.0, 0, 1), 0, 1)
    return IronbowLUT(fit_palette((np.stack([b, g, r], 1) * 255).astype(np.float32)), np.arange(256, dtype=np.uint8))


def _scene(h=96, w=128):
    yy, xx = np.mgrid[0:h, 0:w]
    g = (40 + 120 * xx / w).astype(np.float32)
    g[(yy // 12 + xx // 16) % 2 == 0] += 50
    g[40:52, 60:76] = 250
    return np.clip(g, 20, 252).astype(np.uint8)


def _offcurve_frac(lut, col):
    px = col.reshape(-1, 3).astype(np.float32)
    d = np.sqrt(((px[:, None, :] - lut.palette[None]) ** 2).sum(2).min(1))
    return float((d > 15).mean())


class TestChromaDown(unittest.TestCase):
    def test_one_equals_default(self):
        lut = _lut(); g = _scene()
        self.assertTrue(np.array_equal(lut.colorize(g, 95, sampling='444', chroma_down=1), lut.colorize(g, 95, sampling='444')))

    def test_keeps_luma_and_adds_offcurve(self):
        lut = _lut(); g = _scene()
        a = lut.colorize(g, None, chroma_down=1); b = lut.colorize(g, None, chroma_down=4)
        ya = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(int); yb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(int)
        self.assertLess(np.abs(ya - yb).mean(), 2.0)
        self.assertGreater(_offcurve_frac(lut, b), 5 * max(_offcurve_frac(lut, a), 0.002))

    def test_rejects_invalid(self):
        lut = _lut()
        with self.assertRaises(ValueError):
            lut.colorize(_scene(), 95, chroma_down=0)


if __name__ == "__main__":
    unittest.main()
