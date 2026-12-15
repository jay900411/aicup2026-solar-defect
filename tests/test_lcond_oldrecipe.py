"""舊配方批次表：官標位置各組相同，只換可變位置；權重 8/1；只用標準函式庫。"""
import importlib.util
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools/seg0_blob'))


class OldRecipeTables(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('lcond_oldrecipe'), '缺少舊配方批次表入口')
        import lcond_oldrecipe as m
        self.m = m
        self.labels = ['hotspot' if i % 10 == 0 else 'solar_panel' for i in range(200)] + ['hotspot' if i % 2 else 'solar_panel' for i in range(60)]

    def test_official_slots_identical_and_only_variable_slots_change(self):
        t = self.m.build_tables(self.labels, n0=200, small=20, full=60, seed=0, steps=50, base=10, var=6, low=2)
        self.assertEqual(set(t), {'zero', 'small_low', 'full_low', 'full_high'})
        for s in range(50):
            rows = {k: v[s] for k, v in t.items()}
            self.assertTrue(all(len(r) == 16 for r in rows.values()))
            base = rows['zero'][:10]
            self.assertTrue(all(r[:10] == base for r in rows.values()))
            self.assertTrue(all(i < 200 for i in rows['zero']))
            self.assertEqual(rows['small_low'][12:], rows['zero'][12:]); self.assertEqual(rows['full_low'][12:], rows['zero'][12:])
            self.assertTrue(all(200 <= i < 220 for i in rows['small_low'][10:12])); self.assertTrue(all(200 <= i < 260 for i in rows['full_low'][10:12]))
            self.assertTrue(all(200 <= i < 260 for i in rows['full_high'][10:]))
            self.assertEqual(rows['full_high'][10:12], rows['full_low'][10:12])
        self.assertEqual(t, self.m.build_tables(self.labels, n0=200, small=20, full=60, seed=0, steps=50, base=10, var=6, low=2))
        self.assertNotEqual(t, self.m.build_tables(self.labels, n0=200, small=20, full=60, seed=1, steps=50, base=10, var=6, low=2))

    def test_weights_favor_hotspots_eight_to_one(self):
        t = self.m.build_tables(self.labels, n0=200, small=20, full=60, seed=3, steps=2000, base=10, var=6, low=2)
        off = [i for r in t['zero'] for i in r[:10]]; hot = sum(self.labels[i] == 'hotspot' for i in off) / len(off)
        self.assertAlmostEqual(hot, 8 * 20 / (8 * 20 + 180), delta=0.02)
        par = [i for r in t['full_high'] for i in r[10:]]; ph = sum(self.labels[i] == 'hotspot' for i in par) / len(par)
        self.assertAlmostEqual(ph, 8 * 30 / (8 * 30 + 30), delta=0.02)


def _half_case():
    import lcond_oldrecipe as m
    import lcond_half as h
    labels = ['hotspot' if i % 10 == 0 else 'solar_panel' for i in range(200)] + ['hotspot' if i % 2 else 'solar_panel' for i in range(60)]
    old = m.build_tables(labels, n0=200, small=20, full=60, seed=2, steps=40, base=10, var=6, low=2)['full_low']
    new = h.build_half_tables(labels, n0=200, full=60, seed=2, steps=40, base=10, var=6, half=1)
    return labels, old, new


class HalfPaired(unittest.TestCase):
    def test_half_paired(self):
        labels, old, new = _half_case()
        for a, b in zip(old, new):
            self.assertEqual(a[:10], b[:10]); self.assertEqual(a[12:], b[12:])
            self.assertEqual([labels[i] for i in b[10:12]], ['hotspot', 'solar_panel']); self.assertTrue(all(200 <= i < 260 for i in b[10:12]))


if __name__ == '__main__':
    unittest.main()
