"""每張影格的直方圖等化（11/17）：真實段 0 偽彩色每張的色階分布幾乎平坦（正規化熵 0.985、CDF 偏差 0.079、最熱 10% 攤在約 25 階），
是直方圖等化型自動增益；訓練灰階是線性增益。訓練與測試都先做每張等化，讓兩邊同一個家族。只用合成影像。
需要 numpy／cv2，在 5090 上跑：python -m unittest tests.test_frame_eq"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

import numpy as np  # noqa: E402

from spkit.data.ironbow import BLACK_T, equalize_frame  # noqa: E402


def _peaky(seed=0):
    rng = np.random.default_rng(seed)
    g = np.clip(rng.normal(100, 8, (120, 160)), 20, 240)
    g[50:60, 70:85] = 200  # 小熱斑
    g[:, :10] = 0  # 塗黑區
    return g.round().astype(np.uint8)


class TestFrameEq(unittest.TestCase):
    def test_flat_cdf(self):
        out = equalize_frame(_peaky())
        v = np.sort(out[out > BLACK_T].astype(float))
        cdf = np.arange(1, len(v) + 1) / len(v)
        lin = (v - v.min()) / (v.max() - v.min())
        self.assertLess(np.abs(cdf - lin).max(), 0.06)

    def test_monotonic(self):
        g = _peaky(); out = equalize_frame(g)
        m = g > BLACK_T
        order = np.argsort(g[m], kind='stable')
        self.assertTrue(np.all(np.diff(out[m][order].astype(int)) >= 0))

    def test_black_kept(self):
        g = _peaky(); out = equalize_frame(g)
        self.assertEqual(int(out[g <= BLACK_T].max()), 0)
        self.assertGreater(int(out[g > BLACK_T].min()), BLACK_T)

    def test_idempotent(self):
        once = equalize_frame(_peaky()); twice = equalize_frame(once)
        self.assertLess(np.abs(once.astype(int) - twice.astype(int)).mean(), 2.0)

    def test_hot_spot_on_top(self):
        g = _peaky(); out = equalize_frame(g)
        self.assertGreaterEqual(int(out[55, 75]), 250)


if __name__ == "__main__":
    unittest.main()
