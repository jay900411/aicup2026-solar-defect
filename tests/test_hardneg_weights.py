"""困難負例加權（11/25）：官方標正常、但留群折預測給高熱點機率的列，在正常列之間加權；正常列總權重不變、異常列不動。
只用標準函式庫：python3 tests/test_hardneg_weights.py"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))


class TestHardnegWeights(unittest.TestCase):
    def setUp(self):
        from spkit.entity_weights import hardneg_sampler_weights
        self.f = hardneg_sampler_weights
        self.labels = [0, 0, 0, 0, 1, 1]
        self.base = [1.0, 1.0, 1.0, 1.0, 8.0, 8.0]
        self.keys = ['a|0', 'a|1', 'b|0', 'b|1', 'c|0', 'c|1']

    def test_factor_one_is_identity(self):
        w, n = self.f(self.base, self.labels, self.keys, {'a|0'}, 1.0)
        self.assertEqual(w, self.base)
        self.assertEqual(n, 1)

    def test_hard_normals_upweighted_and_normal_total_kept(self):
        w, n = self.f(self.base, self.labels, self.keys, {'a|0', 'b|1'}, 5.0)
        self.assertEqual(n, 2)
        self.assertAlmostEqual(sum(w[:4]), 4.0)
        self.assertAlmostEqual(w[0] / w[1], 5.0)
        self.assertAlmostEqual(w[3] / w[2], 5.0)
        self.assertEqual(w[4:], [8.0, 8.0])

    def test_anomaly_rows_in_hard_set_are_not_touched(self):
        w, n = self.f(self.base, self.labels, self.keys, {'c|0'}, 5.0)
        self.assertEqual(n, 0)
        self.assertEqual(w, self.base)

    def test_respects_existing_normal_weights(self):
        base = [2.0, 1.0, 1.0, 0.0, 8.0, 8.0]
        w, n = self.f(base, self.labels, self.keys, {'a|0'}, 3.0)
        self.assertAlmostEqual(sum(w[:4]), 4.0)
        self.assertAlmostEqual(w[0] / w[1], 6.0)
        self.assertEqual(w[3], 0.0)

    def test_bad_inputs_raise(self):
        with self.assertRaises(ValueError):
            self.f(self.base, self.labels[:-1], self.keys, set(), 2.0)
        with self.assertRaises(ValueError):
            self.f(self.base, self.labels, self.keys, set(), 0.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
