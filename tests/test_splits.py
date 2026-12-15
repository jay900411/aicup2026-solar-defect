"""分折定義。fold D：只留出密集陣列、影格很少的 G08、G09、G12，其餘全部訓練。
用途：偵測器品質接近測試端用的 fold A，又能在「偵測器沒看過的密集陣列」上誠實評估框幾何（群組內的框接近背下來的標註，會讓貼齊看起來變差）。
純 Python，本機可跑。"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

from spkit.data.splits import FOLDS, fold_frames  # noqa: E402


class FoldDTest(unittest.TestCase):
    def test_fold_d_holds_out_only_the_small_dense_groups(self):
        self.assertEqual(FOLDS['D'], ['G08', 'G09', 'G12'])

    def test_fold_d_split_puts_only_those_groups_in_validation(self):
        groups = {'f1': 'G08', 'f2': 'G09', 'f3': 'G12', 'f4': 'G02', 'f5': 'G04', 'f6': 'G01'}
        train, val = fold_frames(groups, 'D')
        self.assertEqual(val, ['f1', 'f2', 'f3'])
        self.assertEqual(train, ['f4', 'f5', 'f6'])

    def test_fold_e_holds_out_g04_and_the_dense_groups(self):
        # fold E：G04 由 fold A、fold E 兩個偵測器都沒看過；密集三群由 fold D、fold E 兩個都沒看過 → 可誠實驗證「雙偵測器框平均」
        self.assertEqual(FOLDS['E'], ['G04', 'G08', 'G09', 'G12'])
        train, val = fold_frames({'a': 'G04', 'b': 'G09', 'c': 'G02', 'd': 'G01'}, 'E')
        self.assertEqual(val, ['a', 'b'])
        self.assertEqual(train, ['c', 'd'])

    def test_existing_folds_are_unchanged(self):
        self.assertEqual(FOLDS['A'], ['G04'])
        self.assertEqual(FOLDS['B'], ['G02', 'G03'])


if __name__ == '__main__':
    unittest.main()
