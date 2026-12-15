"""上色函式的 JPEG 色度取樣（11/16）：測試集偽彩色是 q95、4:4:4，舊的模擬是 q90、OpenCV 預設 4:2:0，往返失真大六成多。
需要 numpy／cv2，在 5090 上跑：python -m unittest tests.test_ironbow_colorize"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

import numpy as np  # noqa: E402

from spkit.data.ironbow import IronbowLUT  # noqa: E402

ROOT = Path(sys.executable).parents[2]
LUT = ROOT/'data/derived/ironbow_lut.json'


@unittest.skipUnless(LUT.exists(), 'needs the project LUT on the GPU host')
class ColorizeSamplingTest(unittest.TestCase):
    def setUp(self):
        self.lut = IronbowLUT.load(str(LUT))
        yy, xx = np.mgrid[0:128, 0:160]
        self.gray = (40 + (xx * 1.3 + 30 * np.sin(yy / 5.0)) % 200).astype(np.uint8)

    def mae(self, col):
        back = self.lut.to_gray(col).astype(np.float32)
        return float(np.abs(back - self.gray.astype(np.float32)).mean())

    def test_444_round_trip_is_closer_than_default_420(self):
        d420 = self.mae(self.lut.colorize(self.gray, 95))
        d444 = self.mae(self.lut.colorize(self.gray, 95, sampling='444'))
        self.assertLess(d444, d420)

    def test_default_behaviour_is_unchanged(self):
        a = self.lut.colorize(self.gray, 90)
        b = self.lut.colorize(self.gray, 90, sampling=None)
        self.assertTrue(np.array_equal(a, b))

    def test_unknown_sampling_is_rejected(self):
        with self.assertRaises(ValueError):
            self.lut.colorize(self.gray, 95, sampling='422x')


if __name__ == '__main__':
    unittest.main()
