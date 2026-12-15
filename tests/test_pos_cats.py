"""--pos-cats（11/18）：只把指定成因類型的熱點當正例。檢驗「段 0 只報隱藏電氣型」的假設時，其他類型的熱點要改當負例（正常），
而且清掉類型（類型頭不學它們）；正常列、指定類型的熱點不動；空清單時完全不動；未知類型要報錯；不改到輸入的列。
需要 numpy／torch（train_cls 匯入時會載入）：python -m unittest tests.test_pos_cats"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))


def _rows():
    return [
        {'key': 'a', 'obj': '0', 'label': 'hotspot', 'cat': 'hot_hidden_electrical'},
        {'key': 'a', 'obj': '1', 'label': 'hotspot', 'cat': 'hot_diode_string'},
        {'key': 'b', 'obj': '0', 'label': 'solar_panel', 'cat': ''},
        {'key': 'b', 'obj': '1', 'label': 'hotspot', 'cat': 'hot_panel_broken'},
    ]


class TestRestrictPositiveCats(unittest.TestCase):
    def test_other_types_become_normal_without_type(self):
        from spkit.train_cls import restrict_positive_cats
        out, n = restrict_positive_cats(_rows(), ['hot_hidden_electrical'])
        self.assertEqual(n, 2)
        self.assertEqual([r['label'] for r in out], ['hotspot', 'solar_panel', 'solar_panel', 'solar_panel'])
        self.assertEqual([r['cat'] for r in out], ['hot_hidden_electrical', '', '', ''])

    def test_empty_list_keeps_everything(self):
        from spkit.train_cls import restrict_positive_cats
        rows = _rows()
        out, n = restrict_positive_cats(rows, ['', ' '])
        self.assertEqual(n, 0)
        self.assertEqual(out, rows)

    def test_unknown_type_raises(self):
        from spkit.train_cls import restrict_positive_cats
        with self.assertRaises(ValueError):
            restrict_positive_cats(_rows(), ['hot_not_a_type'])

    def test_input_rows_not_mutated(self):
        from spkit.train_cls import restrict_positive_cats
        rows = _rows()
        restrict_positive_cats(rows, ['hot_hidden_electrical'])
        self.assertEqual(rows, _rows())


if __name__ == "__main__":
    unittest.main()
