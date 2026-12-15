"""拿掉四個輔助數值的登記判定：只看模擬段 0 尺度的前 130 命中與軌跡等權 AP。"""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools/seg0_blob'))
from lcond_nofeat import gap_closes


class GapRule(unittest.TestCase):
    def test_rule(self):
        s = {'s61': {'top_expected': 120, 'track_ap': .90}}
        self.assertTrue(gap_closes(s, {'s61': {'top_expected': 116, 'track_ap': .88}}))
        self.assertFalse(gap_closes(s, {'s61': {'top_expected': 115, 'track_ap': .95}}))
        self.assertFalse(gap_closes(s, {'s61': {'top_expected': 125, 'track_ap': .87}}))


if __name__ == '__main__':
    unittest.main()
