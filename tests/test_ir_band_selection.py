"""偽彩色熱點測量帶：只挑指定影像、半開區間、互斥，且不碰已是熱點（CNN ≥0.05）的模組。"""
import copy
from pathlib import Path
import random
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

PC = 'test/IR/image/pc.jpg'; GR = 'test/IR/image/gray.jpg'; EMPTY = 'test/IR/image/empty.jpg'


def make(p_pc, p_gray, rel_pc=None, rel_gray=None):
    det = {PC: [{'points': []} for _ in p_pc], GR: [{'points': []} for _ in p_gray], EMPTY: []}
    cls = {PC: [{'obj': i, 'p_cls': [1 - p, p, 0.0]} for i, p in enumerate(p_pc)],
           GR: [{'obj': i, 'p_cls': [1 - p, p, 0.0]} for i, p in enumerate(p_gray)], EMPTY: []}
    rel_pc = rel_pc or [0.0] * len(p_pc); rel_gray = rel_gray or [0.0] * len(p_gray)
    rel = {PC: [{'obj': i, 'p_rel': q} for i, q in enumerate(rel_pc)],
           GR: [{'obj': i, 'p_rel': q} for i, q in enumerate(rel_gray)], EMPTY: []}
    colored = {PC: True, GR: False, EMPTY: True}
    return det, cls, rel, colored


def chosen(pdet):
    return {(k, r['obj']) for k, rows in pdet.items() for r in rows if r['p_det'] == 1.0}


class BandTests(unittest.TestCase):
    def setUp(self):
        try:
            from spkit.ir_band_selection import select_band
        except ImportError:
            self.fail('缺少偽彩色熱點測量帶的選取功能')
        self.select = select_band

    def test_half_open_interval_only_on_colored_images(self):
        det, cls, rel, colored = make([0.05, 0.01, 0.0099], [0.02])
        pdet = self.select(det, cls, rel, colored, cnn_low=0.01, cnn_high=0.05)
        self.assertEqual(chosen(pdet), {(PC, 1)})
        self.assertEqual(pdet[EMPTY], [])
        self.assertEqual([r['obj'] for r in pdet[PC]], [0, 1, 2])

    def test_relhot_band_requires_low_cnn_and_high_relhot(self):
        det, cls, rel, colored = make([0.0005, 0.002, 0.0001], [0.0], [0.6, 0.9, 0.4], [0.99])
        pdet = self.select(det, cls, rel, colored, cnn_low=0.0, cnn_high=0.001, rel_min=0.5)
        self.assertEqual(chosen(pdet), {(PC, 0)})

    def test_three_measurement_bands_are_disjoint_and_never_touch_existing_hotspots(self):
        rng = random.Random(7)
        p = [rng.choice([rng.random() * 0.002, rng.random() * 0.02, rng.random() * 0.1, rng.random()]) for _ in range(400)]
        q = [rng.random() for _ in range(400)]
        det, cls, rel, colored = make(p, [0.03] * 5, q, [0.9] * 5)
        bands = [chosen(self.select(det, cls, rel, colored, cnn_low=0.01, cnn_high=0.05)),
                 chosen(self.select(det, cls, rel, colored, cnn_low=0.001, cnn_high=0.01)),
                 chosen(self.select(det, cls, rel, colored, cnn_low=0.0, cnn_high=0.001, rel_min=0.5))]
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertFalse(bands[i] & bands[j])
        for key, obj in set().union(*bands):
            self.assertEqual(key, PC)
            self.assertLess(p[obj], 0.05)
        self.assertTrue(all(bands))

    def test_rejects_invalid_inputs_and_policies(self):
        cases = []
        d = make([0.02], [0.02]); d[1][PC][0]['obj'] = '0'; cases.append((d, {}))
        d = make([0.02, 0.03], [0.02]); d[1][PC][1]['obj'] = 0; cases.append((d, {}))
        d = make([0.02], [0.02]); d[1][PC].pop(); cases.append((d, {}))
        d = make([float('nan')], [0.02]); cases.append((d, {}))
        d = make([0.02], [0.02]); d[2][PC][0]['p_rel'] = 1.5; cases.append((d, {}))
        d = make([0.02], [0.02]); del d[3][GR]; cases.append((d, {}))
        d = make([0.02], [0.02]); d[3][GR] = 'no'; cases.append((d, {}))
        for i, (data, _) in enumerate(cases):
            with self.subTest(case=i), self.assertRaises(ValueError):
                self.select(*data, cnn_low=0.01, cnn_high=0.05)
        for kw in ({'cnn_low': 0.01, 'cnn_high': 0.06}, {'cnn_low': 0.05, 'cnn_high': 0.01}, {'cnn_low': -0.1, 'cnn_high': 0.01},
                   {'cnn_low': 0.0, 'cnn_high': 0.001, 'rel_min': 1.2}):
            with self.subTest(policy=kw), self.assertRaises(ValueError):
                self.select(*make([0.02], [0.02]), **kw)

    def test_does_not_mutate_inputs(self):
        data = make([0.02, 0.0005], [0.02], [0.1, 0.8]); before = copy.deepcopy(data)
        self.select(*data, cnn_low=0.01, cnn_high=0.05)
        self.assertEqual(data, before)


if __name__ == '__main__':
    unittest.main(verbosity=2)
