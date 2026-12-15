"""VLM 當老師的蒸餾（11/17）：段 0 測試切片以 8B VLM 的熱點機率 s 當軟標籤。用兩列表示一個切片：熱點列權重 s×k、正常列權重 (1−s)×k，
兩列加起來的期望損失＝軟標籤交叉熵。訓練程式要支援清單欄位 w（列權重，沒有就是 1）。只用合成資料，不讀任何資料檔。
執行：python -m unittest tests.test_distill（需要 numpy；train_cls 需要 torch）"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

import numpy as np  # noqa: E402

from spkit.distill import merge_distill_rows  # noqa: E402


def _base():
    return [{'idx': '0', 'key': 'train/IR/image/a.jpg', 'frame': 'a', 'group': 'G02', 'obj': '0', 'label': 'hotspot', 'cat': 'hot_x',
             'eo_crack_count': '0', 'rel_mean': '1', 'rel_p95': '2', 'intra_max': '3', 'quad': 'q'},
            {'idx': '1', 'key': 'train/IR/image/a.jpg', 'frame': 'a', 'group': 'G02', 'obj': '1', 'label': 'solar_panel', 'cat': '',
             'eo_crack_count': '0', 'rel_mean': '0', 'rel_p95': '0', 'intra_max': '0', 'quad': 'q'}]


def _extra():
    return [{'idx': '5', 'key': 'test/IR/image/t1.jpg', 'frame': 't1', 'group': '', 'obj': '0', 'label': '', 'cat': '',
             'eo_crack_count': '0', 'rel_mean': '4', 'rel_p95': '5', 'intra_max': '6', 'quad': 'q'},
            {'idx': '7', 'key': 'test/IR/image/t1.jpg', 'frame': 't1', 'group': '', 'obj': '1', 'label': '', 'cat': '',
             'eo_crack_count': '0', 'rel_mean': '0', 'rel_p95': '0', 'intra_max': '0', 'quad': 'q'},
            {'idx': '9', 'key': 'test/IR/image/t2.jpg', 'frame': 't2', 'group': '', 'obj': '0', 'label': '', 'cat': '',
             'eo_crack_count': '0', 'rel_mean': '0', 'rel_p95': '0', 'intra_max': '0', 'quad': 'q'}]


class TestMergeDistillRows(unittest.TestCase):
    def setUp(self):
        self.scores = {('test/IR/image/t1.jpg', 0): 0.8, ('test/IR/image/t1.jpg', 1): 0.1}  # t2 沒有分數 → 跳過
        self.rows, self.src_idx = merge_distill_rows(_base(), 2, _extra(), self.scores, k=0.5)

    def test_base_rows_unchanged_without_explicit_weight(self):
        """base 列不帶 w（空字串）：訓練時照原本的類別加權；只有軟標籤列帶 w（11/17 03:58 更正）。"""
        b = self.rows[:2]
        self.assertEqual([r['idx'] for r in b], ['0', '1'])
        self.assertEqual([r['w'] for r in b], ['', ''])
        self.assertEqual(b[0]['label'], 'hotspot')

    def test_two_rows_per_scored_crop_sharing_one_index(self):
        ex = self.rows[2:]
        self.assertEqual(len(ex), 4)
        self.assertEqual([r['idx'] for r in ex], ['2', '2', '3', '3'])
        self.assertEqual([r['label'] for r in ex], ['hotspot', 'solar_panel', 'hotspot', 'solar_panel'])
        np.testing.assert_allclose([float(r['w']) for r in ex], [0.4, 0.1, 0.05, 0.45], atol=1e-9)
        self.assertTrue(all(r['group'] == 'SEG0' and r['cat'] == '' for r in ex))
        self.assertEqual(ex[0]['rel_mean'], '4')

    def test_source_index_map_for_array_copy(self):
        self.assertEqual(self.src_idx, [5, 7])

    def test_rejects_bad_scores(self):
        with self.assertRaises(ValueError):
            merge_distill_rows(_base(), 2, _extra(), {('test/IR/image/t1.jpg', 0): 1.5}, k=1.0)


class TestSelectExtraRows(unittest.TestCase):
    """交叉擬合：保留折的影格不進訓練；和保留折同一實體模組（重拍群集）的觀測也清掉，避免經重拍洩漏。"""

    def test_holdout_frames_and_purged_clusters_excluded(self):
        from spkit.distill import select_extra_rows
        ex = _extra() + [{'idx': '11', 'key': 'test/IR/image/t3.jpg', 'frame': 't3', 'group': '', 'obj': '0', 'label': '', 'cat': '',
                          'eo_crack_count': '0', 'rel_mean': '0', 'rel_p95': '0', 'intra_max': '0', 'quad': 'q'}]
        fold_of = {'test/IR/image/t1.jpg': 0, 'test/IR/image/t2.jpg': 1, 'test/IR/image/t3.jpg': 0}
        clusters = [[['test/IR/image/t3.jpg', 0], ['test/IR/image/t2.jpg', 0]]]  # t3:0 和保留折的 t2:0 是同一片模組
        kept = select_extra_rows(ex, fold_of, holdout={1}, clusters=clusters)
        self.assertEqual([(r['key'], r['obj']) for r in kept], [('test/IR/image/t1.jpg', '0'), ('test/IR/image/t1.jpg', '1')])

    def test_frames_without_fold_are_dropped(self):
        from spkit.distill import select_extra_rows
        kept = select_extra_rows(_extra(), {'test/IR/image/t1.jpg': 0}, holdout={1}, clusters=[])
        self.assertTrue(all(r['key'] == 'test/IR/image/t1.jpg' for r in kept))


class TestBuildDistillSetCLI(unittest.TestCase):
    """整支工具在極小合成資料上跑：base 的列數不是分塊大小的倍數、輸出比 base 長時，複製不能出錯（11/17 05 的 bug）。"""

    def test_main_on_tiny_synthetic_input(self):
        import csv, json, os, tempfile
        tools = Path(__file__).resolve().parents[1]/'tools'
        sys.path.insert(0, str(tools))
        import build_distill_set as bds
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            td = Path(td)
            base, extra, out = td/'base', td/'extra', td/'out'
            base.mkdir(); extra.mkdir()
            barr = np.arange(5 * 2 * 4 * 4, dtype=np.uint8).reshape(5, 2, 4, 4)
            earr = (np.arange(3 * 2 * 4 * 4) % 251).astype(np.uint8).reshape(3, 2, 4, 4) + 1
            np.save(base/'crops_IR.npy', barr); np.save(extra/'crops_IR.npy', earr)
            fields = list(_base()[0].keys())
            brows = [dict(_base()[i % 2], idx=str(i), obj=str(i)) for i in range(5)]
            erows = [dict(r, idx=str(j)) for j, r in enumerate(_extra())]
            for d, rows in ((base, brows), (extra, erows)):
                with open(d/'manifest_IR.csv', 'w', encoding='utf-8', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
            (td/'vlm.json').write_text(json.dumps({'scores': {'test/IR/image/t1.jpg': [0.8, 0.1], 'test/IR/image/t2.jpg': [0.3]}}), encoding='utf-8')
            (td/'frames.json').write_text(json.dumps({'fold_of_frame': {'test/IR/image/t1.jpg': 0, 'test/IR/image/t2.jpg': 1}}), encoding='utf-8')
            argv = sys.argv
            sys.argv = ['build_distill_set.py', '--base', str(base), '--extra', str(extra), '--vlm', str(td/'vlm.json'),
                        '--frames-json', str(td/'frames.json'), '--out', str(out)]
            try:
                bds.main()
            finally:
                sys.argv = argv
            arr = np.load(out/'crops_IR.npy')
            self.assertEqual(arr.shape, (8, 2, 4, 4))
            np.testing.assert_array_equal(arr[:5], barr)
            np.testing.assert_array_equal(arr[5:], earr[[0, 1, 2]])
            with open(out/'manifest_IR.csv', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 5 + 2 * 3)
            self.assertTrue(os.path.exists(out/'manifest_IR.csv'))


class TestApplyRowWeights(unittest.TestCase):
    """帶 w 的列不套類別放大：取樣權重＝w÷該類別的損失權重，取樣×損失＝w；一對軟標籤列的有效目標勝算＝s/(1−s)。
    沒有 w 的列（訓練集真標註）維持原本的類別加權取樣。（11/17 03:58：原本取樣×8、損失×8，段 0 熱點列變成 64·s）"""

    def test_soft_pair_effective_weight_equals_w(self):
        from spkit.train_cls import apply_row_weights
        rows = [{'w': ''}, {'w': ''}, {'w': '0.3'}, {'w': '0.7'}]
        ytr = np.array([0, 1, 1, 0])
        cls_w = [1.0, 8.0, 8.0]
        base = np.where(ytr == 0, 1.0, 8.0)
        out = apply_row_weights(base, ytr, rows, cls_w)
        np.testing.assert_allclose(out[:2], [1.0, 8.0])
        eff = out * np.asarray(cls_w)[ytr]
        np.testing.assert_allclose(eff[2:], [0.3, 0.7])

    def test_zero_weight_and_missing_column(self):
        from spkit.train_cls import apply_row_weights
        rows = [{'w': '0'}, {}]
        out = apply_row_weights(np.array([8.0, 8.0]), np.array([1, 1]), rows, [1.0, 8.0, 8.0])
        np.testing.assert_allclose(out, [0.0, 8.0])

    def test_rejects_misaligned_lengths(self):
        from spkit.train_cls import apply_row_weights
        with self.assertRaises(ValueError):
            apply_row_weights(np.array([1.0]), np.array([0, 0]), [{}, {}], [1.0, 8.0, 8.0])


class TestRowWeight(unittest.TestCase):
    def test_default_and_values(self):
        from spkit.train_cls import row_weight_multiplier
        np.testing.assert_allclose(row_weight_multiplier([{'w': '0.25'}, {}, {'w': ''}]), [0.25, 1.0, 1.0])

    def test_rejects_negative_or_nan(self):
        from spkit.train_cls import row_weight_multiplier
        with self.assertRaises(ValueError):
            row_weight_multiplier([{'w': '-1'}])
        with self.assertRaises(ValueError):
            row_weight_multiplier([{'w': 'nan'}])


if __name__ == "__main__":
    unittest.main()
