"""段 0 實測成像的訓練模擬（11/17）：build_crops 的 simulate_mode='he' 要把訓練灰階影格整張經過 render_he_pseudocolor
（每張等化→色盤→色度降解析度→JPEG），再用同一個查表反查回灰階，然後才切模組；和測試段 0 偽彩色走同一條反查流程。只用合成資料。
需要 numpy／cv2，在 5090 上跑：python -m unittest tests.test_crops_sim_he"""
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from spkit.data.crops import build_crops, ordered_quad, warp_module  # noqa: E402
from spkit.data.ironbow import IronbowLUT, render_he_pseudocolor  # noqa: E402


def _palette():
    t = np.linspace(0, 1, 256)
    r = np.clip(1.6 * t, 0, 1); g = np.clip(2.2 * t - 0.9, 0, 1); b = np.clip(0.3 + 0.4 * np.sin(np.pi * t), 0, 1)
    return (np.stack([b, g, r], 1) * 255).astype(np.float32)


def _frame(seed=0):
    rng = np.random.default_rng(seed)
    g = np.clip(rng.normal(110, 10, (120, 160)), 20, 240)
    g[50:60, 70:84] = 225
    return g.round().astype(np.uint8)


class TestSimulateHe(unittest.TestCase):
    def test_module_crop_matches_whole_frame_render_then_inversion(self):
        lut = IronbowLUT(_palette(), np.arange(256, dtype=np.uint8))
        g0 = _frame()
        quad = [(40.0, 30.0), (110.0, 30.0), (110.0, 90.0), (40.0, 90.0)]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = str(Path(td)/'f.png')
            cv2.imwrite(p, cv2.cvtColor(g0, cv2.COLOR_GRAY2BGR))
            items = [{'key': 'train/IR/image/f.jpg', 'image_path': p, 'quads': [np.array(quad)], 'labels': ['hotspot'],
                      'cats': [None], 'frame': 'f', 'group': 'G', 'eo_crack_count': 0}]
            build_crops(items, str(Path(td)/'out'), 'IR', lut=lut, simulate=True, simulate_mode='he', sim_quality=95, sim_chroma_down=4)
            arr = np.load(str(Path(td)/'out'/'crops_IR.npy'))
            got = arr[0, 0].copy()
            del arr
        want = warp_module(lut.to_gray(render_he_pseudocolor(g0, lut.palette, jpeg_quality=95, chroma_down=4)), ordered_quad(np.array(quad)))
        np.testing.assert_array_equal(got, want)

    def test_differs_from_quantile_simulation(self):
        lut = IronbowLUT(_palette(), np.arange(256, dtype=np.uint8))
        g0 = _frame(1)
        quad = [(40.0, 30.0), (110.0, 30.0), (110.0, 90.0), (40.0, 90.0)]
        outs = {}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            p = str(Path(td)/'f.png')
            cv2.imwrite(p, cv2.cvtColor(g0, cv2.COLOR_GRAY2BGR))
            for mode in ('he', 'quantile'):
                items = [{'key': 'k', 'image_path': p, 'quads': [np.array(quad)], 'labels': ['solar_panel'], 'cats': [None],
                          'frame': 'f', 'group': 'G', 'eo_crack_count': 0}]
                build_crops(items, str(Path(td)/mode), 'IR', lut=lut, simulate=True, simulate_mode=mode, sim_quality=95, sim_chroma_down=4)
                a = np.load(str(Path(td)/mode/'crops_IR.npy')); outs[mode] = a[0, 0].astype(int); del a
        self.assertGreater(np.abs(outs['he'] - outs['quantile']).mean(), 3.0)


if __name__ == "__main__":
    unittest.main()
