"""熱點域診斷：只在指定 IR 影像保留熱點，其餘熱點改回正常；EO、框與其他物件一律不變。"""
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from spkit import vlm_submission as vs

EO = 'test/EO/image/a.jpg'; IRA = 'test/IR/image/a.jpg'; IRB = 'test/IR/image/b.jpg'


def quad(x):
    return [[x, 0], [x + 1, 0], [x + 1, 1], [x, 1]]


def reference():
    return {EO: [{'label': 'crack', 'points': quad(0), 'reason': '裂'}],
            IRA: [{'label': 'hotspot', 'points': quad(0), 'reason': '熱A'}, {'label': 'solar_panel', 'points': quad(2)}],
            IRB: [{'label': 'hotspot', 'points': quad(0), 'reason': '熱B'}]}


class RestrictTests(unittest.TestCase):
    def setUp(self):
        self.restrict = getattr(vs, 'restrict_ir_hotspots', None)
        self.assertTrue(callable(self.restrict), '缺少只保留指定影像熱點的功能')

    def test_only_hotspots_outside_kept_images_become_normal(self):
        ref = reference(); before = copy.deepcopy(ref)
        candidate, audit = self.restrict(ref, {IRA})
        self.assertEqual(candidate[EO], ref[EO])
        self.assertEqual(candidate[IRA], ref[IRA])
        self.assertEqual(candidate[IRB], [{'label': 'solar_panel', 'points': quad(0)}])
        self.assertEqual((audit['removed_hotspots'], audit['kept_hotspots'], audit['kept_images']), (1, 1, 1))
        self.assertEqual(ref, before)

    def test_empty_keep_set_removes_every_hotspot_but_nothing_else(self):
        candidate, audit = self.restrict(reference(), set())
        self.assertEqual(audit['removed_hotspots'], 2)
        self.assertEqual(candidate[EO], reference()[EO])
        self.assertEqual([o['label'] for o in candidate[IRA]], ['solar_panel', 'solar_panel'])

    def test_rejects_eo_unknown_or_non_set_keep_keys(self):
        for keep in ({EO}, {'test/IR/image/missing.jpg'}, [IRA]):
            with self.subTest(keep=keep), self.assertRaises(ValueError):
                self.restrict(reference(), keep)


class RemovalAuditTests(unittest.TestCase):
    def setUp(self):
        self.audit = getattr(vs, 'audit_ir_removals', None)
        self.assertTrue(callable(self.audit), '缺少只允許 IR 熱點改回正常的差分檢查')

    def test_counts_only_ir_hotspot_to_normal(self):
        new = reference(); new[IRB][0] = {'label': 'solar_panel', 'points': quad(0)}
        self.assertEqual(self.audit(reference(), new)['removed_hotspots'], 1)

    def test_rejects_every_other_change(self):
        cases = []
        x = reference(); x[EO][0]['reason'] = '改'; cases.append(x)
        x = reference(); x[IRA][1]['points'] = quad(3); cases.append(x)
        x = reference(); x[IRA][1] = {'label': 'hotspot', 'points': quad(2), 'reason': '新'}; cases.append(x)
        x = reference(); x[IRA][0]['reason'] = '改'; cases.append(x)
        x = reference(); x[IRB][0] = {'label': 'solar_panel', 'points': quad(0), 'reason': '留'}; cases.append(x)
        x = reference(); x[IRB].pop(); cases.append(x)
        x = reference(); del x[EO]; cases.append(x)
        for i, new in enumerate(cases):
            with self.subTest(case=i), self.assertRaises(ValueError):
                self.audit(reference(), new)


if __name__ == '__main__':
    unittest.main(verbosity=2)
