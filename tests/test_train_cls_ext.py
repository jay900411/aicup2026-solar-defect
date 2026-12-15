"""外部切片（group＝EXT）的訓練支援：分折時一律留在訓練集、從不進驗證；--no-feat 時四個特徵一律歸零（含我們自己的切片）。
執行（5090）：python -I -B -X utf8 tests/test_train_cls_ext.py"""
import csv
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np  # noqa: E402

from spkit.train_cls import CropDS, split_rows  # noqa: E402


def _row(idx, frame, group, label="solar_panel"):
    return {"idx": str(idx), "key": f"k/{frame}.jpg", "frame": frame, "group": group, "obj": "0", "label": label, "cat": "",
            "eo_crack_count": "1", "rel_mean": "10.0", "rel_p95": "20.0", "intra_max": "30.0", "quad": ""}


class SplitExtTest(unittest.TestCase):
    def setUp(self):
        fd, self.csv = tempfile.mkstemp(suffix=".csv"); os.close(fd)
        with open(self.csv, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f); w.writerow(["frame_id", "group"]); w.writerow(["f1", "G01"]); w.writerow(["f2", "G04"])
        self.rows = [_row(0, "f1", "G01"), _row(1, "f2", "G04"), _row(2, "ext_1", "EXT", "hotspot"), _row(3, "ext_2", "EXT")]

    def tearDown(self):
        os.remove(self.csv)

    def test_ext_rows_stay_in_train_for_group_fold(self):
        tr, va = split_rows(self.rows, self.csv, "A", "group", False)
        self.assertEqual(sorted(r["frame"] for r in tr), ["ext_1", "ext_2", "f1"])
        self.assertEqual([r["frame"] for r in va], ["f2"])

    def test_train_all_keeps_everything(self):
        tr, va = split_rows(self.rows, self.csv, "A", "group", True)
        self.assertEqual(len(tr), 4)
        self.assertEqual(va, [])


class NoFeatTest(unittest.TestCase):
    def test_no_feat_zeroes_all_features(self):
        arr = np.full((2, 2, 16, 8), 100, np.uint8)
        rows = [_row(0, "f1", "G01"), _row(1, "ext_1", "EXT", "hotspot")]
        ds = CropDS(arr, rows, "IR", False, no_context=True, no_feat=True)
        for i in range(2):
            x, f, y, c = ds[i]
            self.assertEqual(f.abs().sum().item(), 0.0)
            self.assertEqual(tuple(x.shape), (1, 16, 8))

    def test_default_keeps_features(self):
        arr = np.full((1, 2, 16, 8), 100, np.uint8)
        ds = CropDS(arr, [_row(0, "f1", "G01")], "IR", False, no_context=True)
        x, f, y, c = ds[0]
        self.assertAlmostEqual(f[0].item(), 10.0 / 50.0, places=5)
        self.assertAlmostEqual(f[3].item(), 1.0, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
