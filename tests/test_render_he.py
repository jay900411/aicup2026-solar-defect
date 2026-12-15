"""段 0 式成像（11/17）：每張直方圖等化 → 直接對到色盤階數（等化值線性攤到 0..255）→（選用）色度降解析度、JPEG。
真實段 0 每張色盤階數分布近乎平坦（熵 0.985），色度在邊緣被平均。訓練偵測器時用這種成像，測試直接餵原色。只用合成資料。
執行：python -m unittest tests.test_render_he（需要 numpy、cv2）"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

import numpy as np  # noqa: E402

from spkit.data.ironbow import BLACK_T, render_he_pseudocolor  # noqa: E402


def _palette():
    t = np.linspace(0, 1, 256)
    r = np.clip(1.6 * t, 0, 1); g = np.clip(2.2 * t - 0.9, 0, 1); b = np.clip(0.3 + 0.4 * np.sin(np.pi * t), 0, 1)
    return (np.stack([b, g, r], 1) * 255).astype(np.float32)


def _gray(seed=0):
    rng = np.random.default_rng(seed)
    g = np.clip(rng.normal(110, 12, (96, 128)), 20, 240)
    g[40:50, 60:72] = 235
    g[:, :8] = 0
    return g.round().astype(np.uint8)


def _index(img, pal):
    px = img.reshape(-1, 3).astype(np.float32)
    d = ((px[:, None, :] - pal[None]) ** 2).sum(2)
    return d.argmin(1).reshape(img.shape[:2]), np.sqrt(d.min(1)).reshape(img.shape[:2])


class TestRenderHe(unittest.TestCase):
    def test_exact_palette_colors_without_jpeg_or_chroma(self):
        pal = _palette(); g = _gray()
        out = render_he_pseudocolor(g, pal, jpeg_quality=None, chroma_down=1)
        idx, dist = _index(out, pal)
        self.assertLess(float(dist[g > BLACK_T].max()), 1.0)

    def test_monotonic_and_flat_and_hot_on_top(self):
        pal = _palette(); g = _gray()
        out = render_he_pseudocolor(g, pal, jpeg_quality=None, chroma_down=1)
        idx, _ = _index(out, pal)
        m = g > BLACK_T
        order = np.argsort(g[m], kind='stable')
        self.assertTrue(np.all(np.diff(idx[m][order]) >= 0))
        v = np.sort(idx[m].astype(float))
        cdf = np.arange(1, len(v) + 1) / len(v)
        self.assertLess(np.abs(cdf - (v - v.min()) / (v.max() - v.min())).max(), 0.06)
        self.assertGreaterEqual(int(idx[45, 66]), 250)

    def test_black_stays_black(self):
        out = render_he_pseudocolor(_gray(), _palette(), jpeg_quality=None, chroma_down=1)
        self.assertEqual(int(out[:, :8].max()), 0)

    def test_jpeg_and_chroma_run(self):
        out = render_he_pseudocolor(_gray(), _palette(), jpeg_quality=95, chroma_down=4)
        self.assertEqual(out.shape, (96, 128, 3)); self.assertEqual(out.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
