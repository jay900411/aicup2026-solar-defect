"""由公開熱點分項換算互斥帶的加權命中率（近似 F1≈2T／(P＋G)）。用 11/09 的實際分數當回歸測試。"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

G = 1215


class PublicBandTests(unittest.TestCase):
    def setUp(self):
        try:
            from spkit.public_bands import added_hit_rate, break_even, merged_score, removed_hit_rate, weighted_hits
        except ImportError:
            self.fail('缺少公開分數換算命中率的功能')
        self.hits, self.added, self.removed = weighted_hits, added_hit_rate, removed_hit_rate
        self.breakeven, self.merged = break_even, merged_score

    def test_reproduces_v9_hit_rates(self):
        hits_b, rate_b = self.added(base_pred=545, base_score=0.42939, n_added=272, new_score=0.50301, G=G)
        self.assertAlmostEqual(hits_b, 133.2, places=1)
        self.assertAlmostEqual(rate_b, 0.490, places=3)
        _, rate_c = self.added(base_pred=545, base_score=0.42939, n_added=243, new_score=0.43935, G=G)
        self.assertAlmostEqual(rate_c, 0.256, places=3)
        _, rate_d = self.added(base_pred=545, base_score=0.42939, n_added=400, new_score=0.47073, G=G)
        self.assertAlmostEqual(rate_d, 0.326, places=3)

    def test_break_even_is_half_the_score(self):
        self.assertAlmostEqual(self.breakeven(0.42939), 0.2147, places=4)

    def test_merging_disjoint_bands_adds_hits(self):
        hb, _ = self.added(base_pred=545, base_score=0.42939, n_added=272, new_score=0.50301, G=G)
        hd, _ = self.added(base_pred=545, base_score=0.42939, n_added=400, new_score=0.47073, G=G)
        self.assertAlmostEqual(self.merged(base_pred=545, base_score=0.42939, bands=[(272, hb), (400, hd)], G=G), 0.5276, places=4)

    def test_removed_subset_hit_rate_round_trips(self):
        base_pred, base_hits = 1354, 706.0
        base_score = 2 * base_hits / (base_pred + G)
        new_score = 2 * (base_hits - 0.2 * 128) / (base_pred - 128 + G)
        hits_r, rate_r = self.removed(base_pred=base_pred, base_score=base_score, n_removed=128, new_score=new_score, G=G)
        self.assertAlmostEqual(rate_r, 0.2, places=6)
        self.assertAlmostEqual(hits_r, 25.6, places=6)

    def test_seg0_correction_round_trips_and_is_identity_where_expected(self):
        try:
            from spkit.public_bands import seg0_corrected_rate
        except ImportError:
            self.fail('缺少段 0 公開比例偏高的換算修正')
        k0, score = 0.65 / 0.45, 0.66
        h_true = 0.2
        h_est = k0 * h_true - (k0 - 1) * score / 2          # 全在段 0 的批次，舊換算看到的值
        self.assertAlmostEqual(seg0_corrected_rate(h_est, score, seg0_frac=1.0, k0=k0), h_true, places=9)
        self.assertAlmostEqual(seg0_corrected_rate(0.41, score, seg0_frac=0.0, k0=k0), 0.41, places=12)   # 不在段 0：不修
        self.assertAlmostEqual(seg0_corrected_rate(score / 2, score, seg0_frac=0.7, k0=k0), score / 2, places=12)  # 損益平衡不變
        for bad in (dict(seg0_frac=1.2), dict(seg0_frac=-0.1), dict(k0=0.9)):
            kw = dict(seg0_frac=1.0, k0=k0); kw.update(bad)
            with self.assertRaises(ValueError):
                seg0_corrected_rate(0.3, score, **kw)

    def test_rejects_invalid_inputs(self):
        for kwargs in (dict(base_pred=545, base_score=1.2, n_added=10, new_score=0.5, G=G),
                       dict(base_pred=545, base_score=0.4, n_added=0, new_score=0.5, G=G),
                       dict(base_pred=545, base_score=0.4, n_added=10, new_score=0.5, G=0)):
            with self.assertRaises(ValueError):
                self.added(**kwargs)
        with self.assertRaises(ValueError):
            self.removed(base_pred=100, base_score=0.4, n_removed=100, new_score=0.5, G=G)


if __name__ == '__main__':
    unittest.main(verbosity=2)
