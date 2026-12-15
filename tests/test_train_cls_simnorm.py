"""--sim-crops 搭配 --norm image（11/16）：模擬上色切片的影像內正規化統計要從模擬切片本身算，取到模擬版時用它的統計。
原本兩者不相容（直接報錯）；真實上色（q95、4:4:4、每張自動拉伸）重訓 B 需要兩者一起用。需要 numpy／torch，在 5090 上跑。"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

import numpy as np  # noqa: E402

from spkit.train_cls import attach_norm, attach_sim_norm, image_norm_stats, pick_norm  # noqa: E402


def _rows():
    return [{'key': k, 'idx': str(i), 'obj': str(i % 3), 'label': 'normal', 'cat': ''} for i, k in enumerate(['a'] * 3 + ['b'] * 3)]


class SimNormTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.arr = rng.integers(30, 200, size=(6, 2, 16, 16), dtype=np.uint8)
        self.sim = np.clip(self.arr.astype(np.float32) * 1.4 + 20, 0, 255).astype(np.uint8)
        self.rows = _rows()
        attach_norm(self.rows, self.arr, 'IR')
        attach_sim_norm(self.rows, self.sim, _rows(), 'IR')

    def test_sim_stats_come_from_the_sim_array(self):
        st = image_norm_stats(self.sim, _rows(), 'IR')
        for r, sv in zip(self.rows, st):
            self.assertEqual(r['_norm_sim'][0], (sv[:, 0].tolist(), sv[:, 1].tolist()))
            self.assertNotEqual(r['_norm_sim'][0], r['_norm'])

    def test_pick_norm_uses_sim_stats_for_sim_crops(self):
        r = self.rows[0]
        self.assertEqual(pick_norm(r, 0, 'image'), r['_norm_sim'][0])
        self.assertEqual(pick_norm(r, None, 'image'), r['_norm'])

    def test_pick_norm_is_none_without_image_norm(self):
        self.assertIsNone(pick_norm(self.rows[0], 0, 'none'))
        self.assertIsNone(pick_norm(self.rows[0], None, 'none'))


if __name__ == '__main__':
    unittest.main()
