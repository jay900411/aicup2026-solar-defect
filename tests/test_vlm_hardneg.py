"""VLM 困難負例微調（v3b）的抽樣與加權：留出航次不漏進訓練、困難負例只取訓練航次、負例總權重守恆、同種子可重現。"""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.vlm_hardneg import balanced_positive_sample, epoch_samples, hard_negative_ids, split_by_groups  # noqa: E402


class TestBalancedPositives(unittest.TestCase):
    pos = [f"a{i}" for i in range(8)] + ["b0", "c0"]
    ent = {**{f"a{i}": "A" for i in range(8)}, "b0": "B", "c0": "C"}

    def test_each_entity_equally_likely(self):
        s = balanced_positive_sample(self.pos, self.ent, 6000, random.Random(0))
        counts = {e: sum(1 for x in s if self.ent[x] == e) for e in "ABC"}
        for e in "ABC":
            self.assertAlmostEqual(counts[e] / 6000, 1 / 3, delta=0.03)
        self.assertTrue(set(s) <= set(self.pos))

    def test_same_seed_same_sample(self):
        a = balanced_positive_sample(self.pos, self.ent, 50, random.Random(3))
        b = balanced_positive_sample(self.pos, self.ent, 50, random.Random(3))
        self.assertEqual(a, b)

    def test_missing_entity_raises(self):
        with self.assertRaises(ValueError):
            balanced_positive_sample(self.pos + ["z9"], self.ent, 10, random.Random(0))


def _items():
    out = []
    for g in ("G01", "G02", "G03"):
        for j in range(10):
            out.append({"g": g, "id": f"{g}_n{j}", "hot": False})
        out.append({"g": g, "id": f"{g}_h0", "hot": True})
    return out


class TestSplit(unittest.TestCase):
    def test_holdout_groups_only_in_held(self):
        tr, ho = split_by_groups(_items(), ["G03"])
        self.assertTrue(all(x["g"] == "G03" for x in ho))
        self.assertTrue(all(x["g"] != "G03" for x in tr))
        self.assertEqual(len(tr) + len(ho), len(_items()))

    def test_unknown_holdout_group_raises(self):
        with self.assertRaises(ValueError):
            split_by_groups(_items(), ["G99"])


class TestHardNegatives(unittest.TestCase):
    rows = [["G01", "normal", "a", 0, 1.0, 0.5], ["G01", "normal", "b", 1, 1.0, -2.0], ["G01", "hot", "c", 2, 1.0, 3.0],
            ["G03", "normal", "d", 3, 1.0, 4.0], ["G02", "normal", "e", 4, 1.0, 0.0]]

    def test_only_training_normals_at_or_above_threshold(self):
        got = hard_negative_ids(self.rows, train_groups={"G01", "G02"}, z_min=0.0)
        self.assertEqual(got, {"a|0", "e|4"})


class TestEpochSamples(unittest.TestCase):
    pos = [f"p{i}" for i in range(5)]
    pool = [f"n{i}" for i in range(40)]
    hard = {"n0", "n1", "n2"}

    def test_ctrl_uniform_weights_and_count(self):
        s = epoch_samples(self.pos, self.pool, self.hard, 10, "ctrl", 2.0, random.Random(0))
        neg = [x for x in s if x[1] == 0]
        self.assertEqual(len(neg), 10)
        self.assertTrue(all(w == 1.0 for _, _, w in s))
        self.assertEqual(sorted(x[0] for x in s if x[1] == 1), sorted(self.pos))
        self.assertTrue(all(x[0] in self.pool for x in neg))

    def test_hn_includes_all_hard_and_conserves_negative_weight(self):
        s = epoch_samples(self.pos, self.pool, self.hard, 10, "hn", 2.0, random.Random(0))
        neg = {i: w for i, y, w in s if y == 0}
        self.assertEqual(len(neg), 10)
        self.assertTrue(self.hard <= set(neg))
        self.assertAlmostEqual(sum(neg.values()), 10.0, places=9)
        other = [w for i, w in neg.items() if i not in self.hard]
        self.assertAlmostEqual(neg["n0"] / other[0], 2.0, places=9)
        self.assertTrue(all(w == 1.0 for _, y, w in s if y == 1))

    def test_hn_with_more_hard_than_budget_samples_hard_only(self):
        hard = {f"n{i}" for i in range(15)}
        s = epoch_samples(self.pos, self.pool, hard, 10, "hn", 2.0, random.Random(0))
        neg = [(i, w) for i, y, w in s if y == 0]
        self.assertEqual(len(neg), 10)
        self.assertTrue(all(i in hard for i, _ in neg))
        self.assertAlmostEqual(sum(w for _, w in neg), 10.0, places=9)

    def test_hard_outside_pool_raises(self):
        with self.assertRaises(ValueError):
            epoch_samples(self.pos, self.pool, {"zz"}, 10, "hn", 2.0, random.Random(0))

    def test_budget_larger_than_pool_raises(self):
        with self.assertRaises(ValueError):
            epoch_samples(self.pos, self.pool, self.hard, 41, "ctrl", 2.0, random.Random(0))

    def test_same_seed_same_samples(self):
        a = epoch_samples(self.pos, self.pool, self.hard, 10, "hn", 2.0, random.Random(7))
        b = epoch_samples(self.pos, self.pool, self.hard, 10, "hn", 2.0, random.Random(7))
        self.assertEqual(a, b)

    def test_unknown_arm_raises(self):
        with self.assertRaises(ValueError):
            epoch_samples(self.pos, self.pool, self.hard, 10, "focal", 2.0, random.Random(0))


if __name__ == "__main__":
    unittest.main()
