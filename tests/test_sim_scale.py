"""段 0 尺度模擬（11/18）：build_crops 的 sim_scale_long＝目標模組長邊（像素）。
成像前先把整張影格縮小（INTER_AREA），倍數＝目標÷本影格模組長邊中位數，只縮不放；
等化上色、反查、切片與相對溫度特徵都在縮小後的影格上做；清單的 quad 仍記原始座標（下游用質心對應 GT）。
只用合成資料。需要 numpy／cv2，在 5090 上跑：python -m unittest tests.test_sim_scale"""
from pathlib import Path
import csv
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from spkit.data.crops import build_crops, ordered_quad, relative_temperature, warp_module  # noqa: E402
from spkit.data.ironbow import IronbowLUT, render_he_pseudocolor  # noqa: E402

QUAD = [(40.0, 20.0), (80.0, 20.0), (80.0, 100.0), (40.0, 100.0)]  # 寬 40、長邊 80


def _palette():
    t = np.linspace(0, 1, 256)
    r = np.clip(1.6 * t, 0, 1); g = np.clip(2.2 * t - 0.9, 0, 1); b = np.clip(0.3 + 0.4 * np.sin(np.pi * t), 0, 1)
    return (np.stack([b, g, r], 1) * 255).astype(np.float32)


def _frame(seed=0):
    rng = np.random.default_rng(seed)
    g = np.clip(rng.normal(110, 10, (120, 160)), 20, 240)
    g[50:60, 60:70] = 225
    return g.round().astype(np.uint8)


def _build(td, name, g0, lut, **kw):
    p = str(Path(td)/'f.png')
    cv2.imwrite(p, cv2.cvtColor(g0, cv2.COLOR_GRAY2BGR))
    items = [{'key': 'train/IR/image/f.jpg', 'image_path': p, 'quads': [np.array(QUAD)], 'labels': ['hotspot'],
              'cats': [None], 'frame': 'f', 'group': 'G', 'eo_crack_count': 0}]
    m = build_crops(items, str(Path(td)/name), 'IR', lut=lut, simulate=True, simulate_mode='he', sim_quality=95, sim_chroma_down=4, **kw)
    a = np.load(str(Path(td)/name/'crops_IR.npy')); arr = a.copy(); del a
    with open(m, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    return arr, rows


class TestSimScale(unittest.TestCase):
    def test_downscales_whole_frame_before_render(self):
        lut = IronbowLUT(_palette(), np.arange(256, dtype=np.uint8))
        g0 = _frame()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            arr, rows = _build(td, 's40', g0, lut, sim_scale_long=40.0)
            bgr = cv2.imread(str(Path(td)/'f.png'), cv2.IMREAD_COLOR)
        small = cv2.resize(bgr, (80, 60), interpolation=cv2.INTER_AREA)  # 長邊 80 → 40：整張縮成一半
        gray = lut.to_gray(render_he_pseudocolor(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), lut.palette, jpeg_quality=95, chroma_down=4))
        q0 = ordered_quad(np.array(QUAD)); qs = q0 * np.array([0.5, 0.5], np.float32)
        np.testing.assert_array_equal(arr[0, 0], warp_module(gray, qs))
        self.assertEqual(rows[0]['quad'], ';'.join(f'{x:.1f},{y:.1f}' for x, y in q0))  # 清單記原始座標
        rt, rp, rm = relative_temperature(gray, qs)
        self.assertEqual((rows[0]['rel_mean'], rows[0]['rel_p95'], rows[0]['intra_max']), (f'{rt:.2f}', f'{rp:.2f}', f'{rm:.2f}'))

    def test_no_upscale_when_modules_already_smaller(self):
        lut = IronbowLUT(_palette(), np.arange(256, dtype=np.uint8))
        g0 = _frame(1)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            a_off, r_off = _build(td, 'off', g0, lut)
            a_big, r_big = _build(td, 'big', g0, lut, sim_scale_long=200.0)
        np.testing.assert_array_equal(a_off, a_big)
        self.assertEqual(r_off, r_big)

    def test_scaled_crop_differs_from_native(self):
        lut = IronbowLUT(_palette(), np.arange(256, dtype=np.uint8))
        g0 = _frame(2)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            a_off, _ = _build(td, 'off', g0, lut)
            a_s, _ = _build(td, 's40', g0, lut, sim_scale_long=40.0)
        self.assertGreater(np.abs(a_off[0, 0].astype(int) - a_s[0, 0].astype(int)).mean(), 1.0)


if __name__ == "__main__":
    unittest.main()
