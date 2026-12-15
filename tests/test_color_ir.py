"""原色 IR 分類器（11/17）：段 0 偽彩色不反查、直接用原色切片；訓練影格用段 0 實測成像前向上色（不反查）。
- build_crops(keep_color=True)：IR 切片保留 BGR（形狀和 EO 一樣 (n,2,H,W,3)）；相對溫度特徵仍用查表反查的灰階算。
- CropDS 依切片維度決定通道（灰階 2、原色 6；只看模組時 1／3）。
- train_cls 的 --color 要和切片一致並存進權重檔；classify_crops 依權重檔核對。
只用合成資料。需要 numpy／cv2／torch，在 5090 上跑：python -m unittest tests.test_color_ir"""
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from spkit.data.crops import build_crops, ordered_quad, relative_temperature, warp_module  # noqa: E402
from spkit.data.ironbow import IronbowLUT, render_he_pseudocolor  # noqa: E402

QUAD = [(40.0, 30.0), (110.0, 30.0), (110.0, 90.0), (40.0, 90.0)]


def _palette():
    t = np.linspace(0, 1, 256)
    r = np.clip(1.6 * t, 0, 1); g = np.clip(2.2 * t - 0.9, 0, 1); b = np.clip(0.3 + 0.4 * np.sin(np.pi * t), 0, 1)
    return (np.stack([b, g, r], 1) * 255).astype(np.float32)


def _frame(seed=0):
    rng = np.random.default_rng(seed)
    g = np.clip(rng.normal(110, 10, (120, 160)), 20, 240)
    g[50:60, 70:84] = 225
    return g.round().astype(np.uint8)


def _items(path, label='hotspot'):
    return [{'key': 'k/f.jpg', 'image_path': path, 'quads': [np.array(QUAD)], 'labels': [label], 'cats': [None],
             'frame': 'f', 'group': 'G', 'eo_crack_count': 0}]


def _build(img_bgr, **kw):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        p = str(Path(td)/'f.png')
        cv2.imwrite(p, img_bgr)
        build_crops(_items(p), str(Path(td)/'out'), 'IR', **kw)
        a = np.load(str(Path(td)/'out'/'crops_IR.npy'))
        arr = a.copy(); del a
        import csv
        with open(Path(td)/'out'/'manifest_IR.csv', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
    return arr, rows


class TestBuildCropsKeepColor(unittest.TestCase):
    def setUp(self):
        self.lut = IronbowLUT(_palette(), np.arange(256, dtype=np.uint8))

    def test_test_frame_kept_in_color_features_from_inverted_gray(self):
        col = render_he_pseudocolor(_frame(), self.lut.palette, jpeg_quality=None, chroma_down=1)
        arr, rows = _build(col, lut=self.lut, keep_color=True)
        self.assertEqual(arr.shape, (1, 2, 128, 80, 3))
        q = ordered_quad(np.array(QUAD))
        np.testing.assert_array_equal(arr[0, 0], warp_module(col, q))
        rt, rp, rm = relative_temperature(self.lut.to_gray(col), q)
        self.assertEqual((rows[0]['rel_mean'], rows[0]['rel_p95'], rows[0]['intra_max']), (f'{rt:.2f}', f'{rp:.2f}', f'{rm:.2f}'))

    def test_training_frame_rendered_he_without_inversion(self):
        g0 = _frame(1)
        arr, rows = _build(cv2.cvtColor(g0, cv2.COLOR_GRAY2BGR), lut=self.lut, keep_color=True, simulate=True, simulate_mode='he',
                           sim_quality=95, sim_chroma_down=4)
        col = render_he_pseudocolor(g0, self.lut.palette, jpeg_quality=95, chroma_down=4)
        np.testing.assert_array_equal(arr[0, 0], warp_module(col, ordered_quad(np.array(QUAD))))

    def test_keep_color_needs_lut_and_no_frame_eq(self):
        img = cv2.cvtColor(_frame(), cv2.COLOR_GRAY2BGR)
        with self.assertRaises(ValueError):
            _build(img, lut=None, keep_color=True)
        with self.assertRaises(ValueError):
            _build(img, lut=self.lut, keep_color=True, frame_eq='he')


class TestColorIrTraining(unittest.TestCase):
    def test_cropds_channels_follow_array_dims(self):
        from spkit.train_cls import CropDS
        rng = np.random.default_rng(0)
        arr = rng.integers(0, 256, (3, 2, 16, 8, 3), dtype=np.uint8)
        rows = [{'idx': str(i), 'label': 'solar_panel', 'cat': '', 'eo_crack_count': '0', 'rel_mean': '0', 'rel_p95': '0',
                 'intra_max': '0'} for i in range(3)]
        x, f, y, c = CropDS(arr, rows, 'IR', False, no_context=True)[1]
        self.assertEqual(tuple(x.shape), (3, 16, 8))
        np.testing.assert_allclose(x.numpy(), arr[1, 0].transpose(2, 0, 1) / 255.0, atol=1e-6)
        x6 = CropDS(arr, rows, 'IR', False, no_context=False)[1][0]
        self.assertEqual(tuple(x6.shape), (6, 16, 8))
        g = rng.integers(0, 256, (3, 2, 16, 8), dtype=np.uint8)
        self.assertEqual(tuple(CropDS(g, rows, 'IR', False, no_context=True)[0][0].shape), (1, 16, 8))

    def test_input_channels(self):
        from spkit.train_cls import input_channels
        self.assertEqual([input_channels('IR', True, False), input_channels('IR', False, False), input_channels('IR', True, True),
                          input_channels('IR', False, True), input_channels('EO', True, False), input_channels('EO', False, False)],
                         [1, 2, 3, 6, 3, 6])

    def test_check_color_crops(self):
        from spkit.train_cls import check_color_crops
        check_color_crops(4, 'IR', False); check_color_crops(5, 'IR', True); check_color_crops(5, 'EO', False)
        for args in ((5, 'IR', False), (4, 'IR', True), (5, 'EO', True), (4, 'EO', False)):
            with self.assertRaises(ValueError):
                check_color_crops(*args)


if __name__ == "__main__":
    unittest.main()
