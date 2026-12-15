"""VLM 整張影格判讀（11/17）：標註者看的是整張畫面，不是模組周圍兩倍的切片。full_view 要回傳整張影格的副本，
只在模組四邊形上畫綠框，其他像素不變、原圖不被改動。只用合成資料。需要 numpy／cv2：python -m unittest tests.test_vlm_full_view"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))

import numpy as np  # noqa: E402


class TestFullView(unittest.TestCase):
    def test_whole_frame_with_green_box_only(self):
        from vlm_grade_seg0 import full_view
        rng = np.random.default_rng(0)
        img = rng.integers(0, 200, (120, 160, 3), dtype=np.uint8)
        before = img.copy()
        quad = [[40, 30], [100, 30], [100, 80], [40, 80]]
        out = full_view(img, quad)
        self.assertEqual(out.shape, img.shape)
        np.testing.assert_array_equal(img, before)
        self.assertTrue(np.array_equal(out[30, 70], [0, 255, 0]))
        np.testing.assert_array_equal(out[5:20, 5:20], img[5:20, 5:20])
        np.testing.assert_array_equal(out[50:60, 60:80], img[50:60, 60:80])


if __name__ == "__main__":
    unittest.main()
