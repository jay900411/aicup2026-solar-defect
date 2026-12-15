"""v9d：只挑 CNN 與 relhot 都看不見、VLM 看得見的偽彩色模組；門檻由 CNN 確認熱點的分數錨定。"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

PC = 'test/IR/image/pc.jpg'; PC2 = 'test/IR/image/pc2.jpg'; GR = 'test/IR/image/gray.jpg'


def make(rows_pc, rows_pc2=(), rows_gray=()):
    """每列 (cnn, relhot, vlm)。"""
    data = {PC: list(rows_pc), PC2: list(rows_pc2), GR: list(rows_gray)}
    det = {k: [{'points': []} for _ in v] for k, v in data.items()}
    cls = {k: [{'obj': i, 'p_cls': [1 - c, c, 0.0]} for i, (c, _, _) in enumerate(v)] for k, v in data.items()}
    rel = {k: [{'obj': i, 'p_rel': r} for i, (_, r, _) in enumerate(v)] for k, v in data.items()}
    vlm = {k: [s for _, _, s in v] for k, v in data.items()}
    colored = {PC: True, PC2: True, GR: False}
    return det, cls, rel, colored, vlm


def chosen(pdet):
    return sorted((k, r['obj']) for k, rows in pdet.items() for r in rows if r['p_det'] == 1.0)


class VlmBandTests(unittest.TestCase):
    def setUp(self):
        try:
            from spkit.ir_band_selection import anchor_threshold, select_vlm_band
        except ImportError:
            self.fail('缺少 VLM 測量帶與門檻錨定功能')
        self.anchor, self.select = anchor_threshold, select_vlm_band

    def test_anchor_is_lower_quantile_of_cnn_confirmed_colored_hotspots(self):
        rows = [(0.9, 0, s) for s in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)] + [(0.01, 0, 0.0)]
        det, cls, rel, colored, vlm = make(rows, rows_gray=[(0.9, 0, 0.0)])
        self.assertEqual(self.anchor(det, cls, colored, vlm, quantile=0.2), 0.3)

    def test_selects_only_colored_modules_invisible_to_cnn_and_relhot(self):
        det, cls, rel, colored, vlm = make(
            [(0.0005, 0.4, 0.8), (0.002, 0.1, 0.99), (0.0001, 0.6, 0.99), (0.0002, 0.2, 0.69999), (0.0003, 0.1, 0.7)],
            rows_gray=[(0.0, 0.0, 1.0)])
        pdet, info = self.select(det, cls, rel, colored, vlm, threshold=0.7, cap=10, min_size=1)
        self.assertEqual(chosen(pdet), [(PC, 0), (PC, 4)])
        self.assertEqual((info['pool'], info['passing'], info['kept']), (3, 2, 2))

    def test_cap_keeps_highest_scores_with_stable_tie_break(self):
        det, cls, rel, colored, vlm = make([(0.0, 0.0, 0.9), (0.0, 0.0, 0.95), (0.0, 0.0, 0.9)], [(0.0, 0.0, 0.9)])
        pdet, info = self.select(det, cls, rel, colored, vlm, threshold=0.5, cap=2, min_size=1)
        self.assertEqual(chosen(pdet), [(PC, 0), (PC, 1)])
        self.assertEqual(info['min_kept_score'], 0.9)

    def test_too_small_band_is_refused(self):
        det, cls, rel, colored, vlm = make([(0.0, 0.0, 0.9)])
        with self.assertRaisesRegex(ValueError, 'too small'):
            self.select(det, cls, rel, colored, vlm, threshold=0.5, cap=400, min_size=100)

    def test_rejects_invalid_scores_and_parameters(self):
        good = make([(0.0, 0.0, 0.9), (0.0, 0.0, 0.8)])
        bad_scores = [dict(good[4], **{PC: [0.9]}), dict(good[4], **{PC: [0.9, float('nan')]}), dict(good[4], **{PC: [0.9, 1.5]})]
        for i, vlm in enumerate(bad_scores):
            with self.subTest(case=i), self.assertRaises(ValueError):
                self.select(*good[:4], vlm, threshold=0.5, cap=10, min_size=1)
        for kw in ({'threshold': 0.0}, {'threshold': 0.5, 'cap': 0}, {'threshold': 0.5, 'min_size': 5, 'cap': 4},
                   {'threshold': 0.5, 'cnn_high': 0.2}):
            params = dict({'cap': 10, 'min_size': 1}, **kw)
            with self.subTest(params=params), self.assertRaises(ValueError):
                self.select(*good, **params)


if __name__ == '__main__':
    unittest.main(verbosity=2)
