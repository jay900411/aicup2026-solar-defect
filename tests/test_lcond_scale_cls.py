"""平衡批次重播器與登記的判定規則；只用標準函式庫。"""
import importlib.util
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools/seg0_blob'))


class ScheduleAndVerdict(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('lcond_scale_cls'), '缺少平衡批次重播與判定入口')
        import lcond_scale_cls as m
        self.m = m

    def test_replays_each_epoch_slice_in_order_and_refuses_extra_epochs(self):
        table = [[s * 10 + j for j in range(4)] for s in range(6)]
        smp = self.m.ScheduleSampler(table, steps_per_epoch=3, epochs=2, batch=4)
        self.assertEqual(len(smp), 12)
        self.assertEqual(list(smp), [i for row in table[:3] for i in row])
        self.assertEqual(list(smp), [i for row in table[3:] for i in row])
        with self.assertRaises(ValueError):
            list(smp)
        with self.assertRaises(ValueError):
            self.m.ScheduleSampler(table, steps_per_epoch=4, epochs=2, batch=4)
        with self.assertRaises(ValueError):
            self.m.ScheduleSampler([[1, 2, 3]] * 6, steps_per_epoch=3, epochs=2, batch=4)

    def test_official_part_keeps_step_order(self):
        table = [[25, 3, 30, 7], [1, 40, 2, 41]]
        self.assertEqual(self.m.official_part(table, 20), [[3, 7], [1, 2]])
        with self.assertRaises(ValueError):
            self.m.official_part([[25, 3, 30, 7], [1, 2, 3, 41]], 20)

    def test_verdict_rules(self):
        def arm(ap, seed_ap, track, top, bright):
            return {v: {'ap': ap, 'seed_ap': seed_ap, 'track_ap': track, 'top_expected': top, 'bright_top': bright} for v in ('s61', 'native')}
        y = arm(.90, [.80, .85, .90], .88, 120, 3)
        self.assertEqual(self.m.verdict(arm(.92, [.82, .86, .89], .89, 121, 4), y)[0], 'beats')
        self.assertEqual(self.m.verdict(arm(.89, [.79, .84, .91], .87, 117, 5), y)[0], 'non_inferior')
        self.assertEqual(self.m.verdict(arm(.92, [.82, .86, .89], .89, 115, 3), y)[0], 'worse_or_mixed')
        self.assertEqual(self.m.verdict(arm(.92, [.82, .86, .89], .89, 121, 6), y)[0], 'worse_or_mixed')
        self.assertEqual(self.m.verdict(arm(.87, [.79, .84, .91], .87, 119, 3), y)[0], 'worse_or_mixed')
        mixed = arm(.92, [.82, .86, .89], .89, 121, 3); mixed['native']['seed_ap'] = [.70, .70, .95]
        self.assertNotEqual(self.m.verdict(mixed, y)[0], 'beats')


if __name__ == '__main__':
    unittest.main()
