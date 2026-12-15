"""組檔的航段覆蓋檢查（11/25）：改動前有異常預測、改動後整段變 0 的「航段型態 × 模態 × 標籤」與「大航段 × 模態 × 標籤」要擋下；
另含純 Python 凸多邊形 IoU。只用標準函式庫：python3 tests/test_coverage_guard.py"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

SQ = [[0, 0], [2, 0], [2, 2], [0, 2]]


def obj(label, x=0):
    o = {'label': label, 'points': [[x, 0], [x + 1, 0], [x + 1, 1], [x, 1]]}
    if label != 'solar_panel':
        o['reason'] = 'r'
    return o


# 航段：s1＝大航段（12 張、型態 GA），s2＝小航段（1 張、型態 GA），s3＝小航段（1 張、型態 GB）
SEGS = [{'seg': 1, 'frames': [f'f{i:02d}' for i in range(12)], 'nn_votes': [['GA', 12]]},
        {'seg': 2, 'frames': ['g00'], 'nn_votes': [['GA', 1]]},
        {'seg': 3, 'frames': ['h00'], 'nn_votes': [['GB', 1]]}]


class TestIoU(unittest.TestCase):
    def setUp(self):
        from spkit.coverage_guard import iou
        self.iou = iou

    def test_identical_disjoint_half(self):
        self.assertAlmostEqual(self.iou(SQ, SQ), 1.0)
        self.assertEqual(self.iou(SQ, [[3, 3], [4, 3], [4, 4], [3, 4]]), 0.0)
        self.assertAlmostEqual(self.iou(SQ, [[1, 0], [3, 0], [3, 2], [1, 2]]), 1 / 3)

    def test_orientation_does_not_matter(self):
        self.assertAlmostEqual(self.iou(SQ, SQ[::-1]), 1.0)
        self.assertAlmostEqual(self.iou(SQ[::-1], [[1, 0], [3, 0], [3, 2], [1, 2]][::-1]), 1 / 3)


class TestCheck(unittest.TestCase):
    def setUp(self):
        from spkit.coverage_guard import Segments, check
        self.segs = Segments(SEGS)
        self.check = check

    def sub(self, f00, g00=(), h00=()):
        return {'test/IR/image/f00.jpg': list(f00), 'test/IR/image/g00.jpg': list(g00), 'test/IR/image/h00.jpg': list(h00),
                'test/EO/image/f00.jpg': [obj('solar_panel')]}

    def test_removing_last_of_a_type_is_lost(self):
        before = self.sub([obj('solar_panel')], h00=[obj('hotspot')])
        after = self.sub([obj('solar_panel')], h00=[obj('solar_panel')])
        lost, _ = self.check(before, after, self.segs)
        self.assertIn(('type', 'GB', 'IR', 'hotspot'), lost)

    def test_partial_removal_in_type_is_not_lost(self):
        before = self.sub([obj('solar_panel')], g00=[obj('hotspot')], h00=[obj('hotspot')])
        after = self.sub([obj('solar_panel')], g00=[obj('hotspot')], h00=[obj('solar_panel')])
        lost, _ = self.check(before, after, self.segs)
        self.assertIn(('type', 'GB', 'IR', 'hotspot'), lost)
        self.assertNotIn(('type', 'GA', 'IR', 'hotspot'), lost)

    def test_big_segment_loss_is_lost_even_if_type_survives(self):
        before = self.sub([obj('hotspot')], g00=[obj('hotspot')])
        after = self.sub([obj('solar_panel')], g00=[obj('hotspot')])
        lost, _ = self.check(before, after, self.segs)
        self.assertIn(('seg', 1, 'IR', 'hotspot'), lost)
        self.assertNotIn(('type', 'GA', 'IR', 'hotspot'), lost)

    def test_allow_list_suppresses(self):
        before = self.sub([obj('solar_panel')], h00=[obj('hotspot')])
        after = self.sub([obj('solar_panel')], h00=[obj('solar_panel')])
        lost, _ = self.check(before, after, self.segs, allow=[('type', 'GB', 'IR', 'hotspot')])
        self.assertEqual(lost, [])

    def test_additions_never_lose(self):
        before = self.sub([obj('solar_panel')])
        after = self.sub([obj('hotspot')], h00=[obj('hotspot')])
        lost, table = self.check(before, after, self.segs)
        self.assertEqual(lost, [])
        self.assertEqual(table[('type', 'GB', 'IR', 'hotspot')], (0, 1))

    def test_big_drop_warning(self):
        from spkit.coverage_guard import big_drops
        before = self.sub([obj('hotspot', x) for x in range(10)])
        after = self.sub([obj('hotspot')] + [obj('solar_panel', x) for x in range(1, 10)])
        lost, table = self.check(before, after, self.segs)
        self.assertEqual(lost, [])
        self.assertIn(('seg', 1, 'IR', 'hotspot'), big_drops(table, frac=0.8))


if __name__ == '__main__':
    unittest.main(verbosity=2)
