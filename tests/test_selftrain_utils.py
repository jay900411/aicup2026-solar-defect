"""沒標註的自適應（11/19 02:23 登記）用的純邏輯：用模型自己的分數挑偽標註、依影格分折。只用合成資料。
在 5090 上跑：python -m unittest tests.test_selftrain_utils"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

from spkit.selftrain_utils import frame_folds, pseudo_labels  # noqa: E402


class TestPseudoLabels(unittest.TestCase):
    def test_top_and_bottom_fractions(self):
        scores = {('f', i): float(i) for i in range(100)}  # 0..99
        lab = pseudo_labels(scores, pos_frac=0.05, neg_frac=0.5)
        pos = sorted(i for (_, i), v in lab.items() if v == 'hotspot')
        neg = sorted(i for (_, i), v in lab.items() if v == 'solar_panel')
        self.assertEqual(pos, list(range(95, 100)))
        self.assertEqual(neg, list(range(0, 50)))
        self.assertTrue(all(lab[('f', i)] is None for i in range(50, 95)))

    def test_ties_at_cut_do_not_split_arbitrarily_by_key(self):
        scores = {('a', 0): 1.0, ('b', 0): 1.0, ('c', 0): 0.0, ('d', 0): 0.0}
        lab = pseudo_labels(scores, pos_frac=0.25, neg_frac=0.25)
        self.assertEqual(sum(v == 'hotspot' for v in lab.values()), 0)  # 同分跨過門檻時寧可不標
        self.assertEqual(sum(v == 'solar_panel' for v in lab.values()), 0)

    def test_positive_and_negative_never_overlap(self):
        scores = {('f', i): float(i % 3) for i in range(30)}
        lab = pseudo_labels(scores, pos_frac=0.6, neg_frac=0.6)
        self.assertFalse(any(v == 'hotspot' and scores[k] <= min(scores.values()) for k, v in lab.items()))
        self.assertEqual(len(lab), 30)


class TestFrameFolds(unittest.TestCase):
    def test_every_frame_once_and_balanced(self):
        frames = [f'train_{i:04d}' for i in range(23)]
        fo = frame_folds(frames, k=4, seed=0)
        self.assertEqual(set(fo), set(frames))
        sizes = [sum(1 for v in fo.values() if v == f) for f in range(4)]
        self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_deterministic(self):
        frames = [f'x{i}' for i in range(10)]
        self.assertEqual(frame_folds(frames, 3, seed=1), frame_folds(list(reversed(frames)), 3, seed=1))


if __name__ == "__main__":
    unittest.main()
