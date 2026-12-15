"""v5c＋relhot top-1：選取語意必須等同 tools/merge_relhot.py，候選只能把 IR 正常改成熱點。"""
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from spkit import vlm_submission as vs

IR = 'test/IR/image/a.jpg'; IR2 = 'test/IR/image/b.jpg'; EO = 'test/EO/image/a.jpg'


def quad(x):
    return [[x, 0], [x + 1, 0], [x + 1, 1], [x, 1]]


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.select = getattr(vs, 'select_relhot_top1', None)
        self.assertTrue(callable(self.select), '缺少 relhot top-1 選取')
        self.det = {IR: [{'points': quad(0)}, {'points': quad(2)}, {'points': quad(4)}], IR2: []}

    def test_ties_keep_relhot_file_order_like_merge_tool(self):
        rel = {IR: [{'obj': 2, 'p_rel': .4}, {'obj': 0, 'p_rel': .9}, {'obj': 1, 'p_rel': .9}], IR2: []}
        self.assertEqual(self.select(self.det, rel, .3)[IR], [{'obj': 0, 'p_det': 1.0}, {'obj': 1, 'p_det': 0.0}, {'obj': 2, 'p_det': 0.0}])
        rel[IR] = [rel[IR][2], rel[IR][1], rel[IR][0]]
        self.assertEqual(self.select(self.det, rel, .3)[IR], [{'obj': 0, 'p_det': 0.0}, {'obj': 1, 'p_det': 1.0}, {'obj': 2, 'p_det': 0.0}])

    def test_threshold_is_inclusive_and_only_one_candidate_per_image(self):
        rel = {IR: [{'obj': 0, 'p_rel': .3}, {'obj': 1, 'p_rel': .29999}, {'obj': 2, 'p_rel': .1}], IR2: []}
        self.assertEqual([r['p_det'] for r in self.select(self.det, rel, .3)[IR]], [1.0, 0.0, 0.0])
        rel[IR][0]['p_rel'] = .29999
        self.assertEqual([r['p_det'] for r in self.select(self.det, rel, .3)[IR]], [0.0, 0.0, 0.0])

    def test_empty_image_returns_empty_rows(self):
        rel = {IR: [{'obj': i, 'p_rel': .1} for i in range(3)], IR2: []}
        self.assertEqual(self.select(self.det, rel, .3)[IR2], [])

    def test_rejects_missing_duplicate_extra_or_invalid_scores(self):
        good = {IR: [{'obj': i, 'p_rel': .5} for i in range(3)], IR2: []}
        bad = []
        x = copy.deepcopy(good); x[IR].pop(); bad.append(x)
        x = copy.deepcopy(good); x[IR][2]['obj'] = 1; bad.append(x)
        x = copy.deepcopy(good); x['test/IR/image/c.jpg'] = []; bad.append(x)
        x = copy.deepcopy(good); x[IR][0]['p_rel'] = float('nan'); bad.append(x)
        x = copy.deepcopy(good); x[IR][0]['p_rel'] = 1.2; bad.append(x)
        x = copy.deepcopy(good); x[IR][0]['obj'] = '0'; bad.append(x)
        x = copy.deepcopy(good); del x[IR2]; bad.append(x)
        for i, rel in enumerate(bad):
            with self.subTest(case=i), self.assertRaises(ValueError):
                self.select(self.det, rel, .3)


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.audit = getattr(vs, 'audit_ir_additions', None)
        self.assertTrue(callable(self.audit), '缺少只允許 IR 新增熱點的差分檢查')
        self.ref = {EO: [{'label': 'crack', 'points': quad(0), 'reason': '裂'}],
                    IR: [{'label': 'hotspot', 'points': quad(0), 'reason': '熱'}, {'label': 'solar_panel', 'points': quad(2)}]}

    def test_counts_only_ir_normal_to_hotspot(self):
        new = copy.deepcopy(self.ref); new[IR][1] = {'label': 'hotspot', 'points': quad(2), 'reason': '新'}
        self.assertEqual(self.audit(self.ref, new), {'added_hotspots': 1, 'frames': 2, 'objects': 3,
                                                    'eo_unchanged': True, 'geometry_unchanged': True,
                                                    'existing_anomalies_unchanged': True})

    def test_rejects_every_other_kind_of_change(self):
        cases = []
        x = copy.deepcopy(self.ref); x[EO][0]['reason'] = '改'; cases.append(x)
        x = copy.deepcopy(self.ref); x[IR][1]['points'] = quad(3); cases.append(x)
        x = copy.deepcopy(self.ref); x[IR][0] = {'label': 'solar_panel', 'points': quad(0)}; cases.append(x)
        x = copy.deepcopy(self.ref); x[IR][0]['reason'] = '改'; cases.append(x)
        x = copy.deepcopy(self.ref); x[IR][1] = {'label': 'hotspot', 'points': quad(2)}; cases.append(x)
        x = copy.deepcopy(self.ref); x[IR].append({'label': 'hotspot', 'points': quad(6), 'reason': '多'}); cases.append(x)
        x = copy.deepcopy(self.ref); del x[EO]; cases.append(x)
        x = copy.deepcopy(self.ref); x[EO][0] = {'label': 'solar_panel', 'points': quad(0)}; cases.append(x)
        for i, new in enumerate(cases):
            with self.subTest(case=i), self.assertRaises(ValueError):
                self.audit(self.ref, new)


if __name__ == '__main__':
    unittest.main(verbosity=2)
