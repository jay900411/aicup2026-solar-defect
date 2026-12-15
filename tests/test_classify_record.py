"""classify_crops 的輸出紀錄（11/19）：p_cls／p_cat 照舊捨入到 5 位小數（下游相容），另外多存 lp_cls（log 機率，不在機率空間捨入）。
崩塌的航次和段 0 熱點機率常在 1e-6～1e-5，機率捨入後同分會讓排序退回到影格順序；lp_cls 要保留這些差異。
需要 numpy／torch，在 5090 上跑：python -m unittest tests.test_classify_record"""
from pathlib import Path
import math
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

from spkit.classify_crops import make_record  # noqa: E402


class TestMakeRecord(unittest.TestCase):
    def test_p_cls_format_unchanged(self):
        r = make_record(7, [0.123456789, 0.876543211, 0.0], [0.5, 0.5], [math.log(0.123456789), math.log(0.876543211), -30.0])
        self.assertEqual(r['obj'], 7)
        self.assertEqual(r['p_cls'], [0.12346, 0.87654, 0.0])
        self.assertEqual(r['p_cat'], [0.5, 0.5])

    def test_tiny_probabilities_keep_order_in_log_space(self):
        a = make_record(0, [1 - 3e-7, 3e-7, 0.0], [1.0], [math.log(1 - 3e-7), math.log(3e-7), -40.0])
        b = make_record(1, [1 - 1e-6, 1e-6, 0.0], [1.0], [math.log(1 - 1e-6), math.log(1e-6), -40.0])
        self.assertEqual(a['p_cls'][1], 0.0)  # 機率空間捨入後同分（舊行為）
        self.assertEqual(b['p_cls'][1], 0.0)
        self.assertLess(a['lp_cls'][1], b['lp_cls'][1])  # log 空間仍分得開
        self.assertAlmostEqual(a['lp_cls'][1], math.log(3e-7), places=5)


if __name__ == "__main__":
    unittest.main()
