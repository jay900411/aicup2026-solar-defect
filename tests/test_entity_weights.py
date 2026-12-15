"""按實體平分異常樣本的取樣權重（訓練熱點約 15 片實體、一片被拍 155 次，不能讓它佔 155 倍權重）。純 Python，本機可跑。
規格：只在「有實體編號」的異常列之間平分（這些列的總權重不變）；沒有編號的異常列（例如外部資料）維持 anomaly_weight，
避免把比賽自己的少數實體淹沒在大量外部單張之下。"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))


class EntityWeightTests(unittest.TestCase):
    def setUp(self):
        try:
            from spkit.entity_weights import balanced_sampler_weights
        except ImportError:
            self.fail('缺少按實體平分取樣權重的功能')
        self.f = balanced_sampler_weights

    def test_normals_keep_weight_one_and_anomaly_total_is_unchanged(self):
        labels = [0, 0, 1, 1, 1, 1, 0, 1]
        ents = [None, None, 'a', 'a', 'a', 'b', None, None]
        w = self.f(labels, ents, 8.0)
        self.assertEqual([w[i] for i in (0, 1, 6)], [1.0, 1.0, 1.0])
        self.assertAlmostEqual(sum(w[i] for i in range(len(w)) if labels[i]), 8.0 * 5, places=9)

    def test_each_mapped_entity_gets_equal_mass_and_mapped_total_is_kept(self):
        labels = [1, 1, 1, 1, 1, 1]
        ents = ['big', 'big', 'big', 'big', 'small', None]
        w = self.f(labels, ents, 2.0)
        self.assertAlmostEqual(sum(w[:4]), w[4], places=9)            # 兩個實體各半
        self.assertAlmostEqual(sum(w[:5]), 2.0 * 5, places=9)         # 有編號的 5 列總量不變
        self.assertEqual(w[5], 2.0)                                   # 沒編號的維持原權重

    def test_unmapped_anomalies_are_not_diluted_by_many_rows(self):
        labels = [1] * 4 + [1] * 100
        ents = ['e1', 'e1', 'e1', 'e2'] + [None] * 100
        w = self.f(labels, ents, 8.0)
        self.assertAlmostEqual(sum(w[:4]), 8.0 * 4, places=9)         # 比賽實體的總量不被外部列稀釋
        self.assertTrue(all(x == 8.0 for x in w[4:]))

    def test_entity_shared_across_labels_only_counts_anomaly_rows(self):
        labels = [1, 0, 1]
        ents = ['e', 'e', 'f']
        w = self.f(labels, ents, 4.0)
        self.assertEqual(w[1], 1.0)
        self.assertAlmostEqual(w[0], w[2], places=9)

    def test_match_rows_to_gt_by_centroid(self):
        try:
            from spkit.entity_weights import match_by_centroid
        except ImportError:
            self.fail('缺少用質心把切片列對回 GT 模組的功能')
        gt = [(10.0, 10.0), (50.0, 10.0), (90.0, 10.0)]
        rows = [(11.0, 9.0), (49.0, 11.0), (12.0, 10.5), (300.0, 300.0)]   # 同一個 GT 可以對到多列（切片清單每個模組兩列）
        self.assertEqual(match_by_centroid(rows, gt, max_dist=5.0), [0, 1, 0, None])
        self.assertEqual(match_by_centroid([], gt, max_dist=5.0), [])
        self.assertEqual(match_by_centroid(rows[:1], [], max_dist=5.0), [None])

    def test_no_anomalies_and_bad_inputs(self):
        self.assertEqual(self.f([0, 0], [None, None], 8.0), [1.0, 1.0])
        with self.assertRaises(ValueError):
            self.f([0, 1], [None], 8.0)
        with self.assertRaises(ValueError):
            self.f([0, 1], [None, None], 0.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
