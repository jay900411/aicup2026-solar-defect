"""訓練擴增的翻轉開關（11/18）：標註慣例有方向性（熱在模組左側幾乎從不是熱點），左右／上下翻轉讓分類器學成對稱、學不到這個慣例。
CropDS 的 hflip／vflip 關掉時訓練樣本絕不翻轉；預設（開）時照舊會翻；而且不論開關，亂數消耗的順序和舊版相同（預設配方可重現）。
只用合成資料。需要 numpy／torch：python -m unittest tests.test_flip_switch"""
from pathlib import Path
import random
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

import numpy as np  # noqa: E402


def _data():
    arr = np.zeros((1, 2, 16, 8), np.uint8)
    arr[0, 0, :, :2] = 250   # 左緣亮
    arr[0, 0, :4, :] = np.maximum(arr[0, 0, :4, :], 120)  # 上緣稍亮
    rows = [{'idx': '0', 'label': 'solar_panel', 'cat': '', 'eo_crack_count': '0', 'rel_mean': '0', 'rel_p95': '0', 'intra_max': '0'}]
    return arr, rows


class TestFlipSwitch(unittest.TestCase):
    def _draws(self, **kw):
        from spkit.train_cls import CropDS
        arr, rows = _data()
        ds = CropDS(arr, rows, 'IR', True, p_resample=0.0, no_context=True, **kw)
        random.seed(0); np.random.seed(0)
        out = []
        for _ in range(64):
            x = ds[0][0].numpy()[0]
            out.append((x[:, :2].mean() > x[:, -2:].mean(), x[:4].mean() > x[-4:].mean()))
        return out

    def test_no_flip_when_disabled(self):
        d = self._draws(hflip=False, vflip=False)
        self.assertTrue(all(left for left, _ in d))
        self.assertTrue(all(top for _, top in d))

    def test_default_still_flips(self):
        d = self._draws()
        self.assertTrue(any(not left for left, _ in d))
        self.assertTrue(any(not top for _, top in d))

    def test_rng_consumption_unchanged(self):
        from spkit.train_cls import CropDS
        arr, rows = _data()
        seqs = []
        for kw in ({}, {'hflip': False, 'vflip': False}):
            ds = CropDS(arr, rows, 'IR', True, p_resample=0.0, no_context=True, **kw)
            random.seed(1); np.random.seed(1)
            for _ in range(5):
                ds[0]
            seqs.append(random.random())
        self.assertEqual(seqs[0], seqs[1])


if __name__ == "__main__":
    unittest.main()
