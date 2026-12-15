import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import color_vlm_newboards as nb


def box(x, y, s=10, label='solar_panel', reason=None):
    o = {'label': label, 'points': [[x, y], [x+s, y], [x+s, y+s], [x, y+s]]}
    if reason: o['reason'] = reason
    return o


class NewBoardsTest(unittest.TestCase):
    def setUp(self):
        A, B, C, G = 'test/IR/image/test_001.jpg', 'test/IR/image/test_002.jpg', 'test/IR/image/test_003.jpg', 'test/IR/image/test_900.jpg'
        self.keys = A, B, C, G
        self.base = {A: [box(0, 0), box(50, 0), box(100, 0, label='hotspot', reason='r1')],
                     B: [box(0, 0), box(50, 0)], C: [box(0, 0)], G: [box(0, 0)],
                     'test/EO/image/test_001.jpg': []}
        self.cand = {k: [dict(o) for o in v] for k, v in self.base.items()}
        for k, i in ((A, 0), (A, 1), (B, 0), (B, 1), (C, 0), (G, 0)):
            self.cand[k][i] = box(*self.base[k][i]['points'][0], label='hotspot', reason='r1')
        self.seg = {'test_001': 0, 'test_002': 0, 'test_003': 0, 'test_900': 7}
        # 實體：A0 與 B0 同一片板（B0 以前當過熱點）；A1 與 B1 同一片板（沒人當過熱點）；A1 的板另一張 A2 現在是熱點？不：A2 另成一片
        clusters = [[(A, 0), (B, 0)], [(A, 1), (B, 1)], [(A, 2)]]
        self.ent, self.members = nb.entity_table(clusters, self.base, self.base)
        self.docs = [('v9c', {B: [box(0, 0, label='hotspot', reason='r1'), box(50, 0)]}), ('v10', {C: [box(0, 0, label='hotspot', reason='r1')]})]

    def test_classes_follow_upload_history_and_boards(self):
        A, B, C, G = self.keys
        added = nb.additions(self.base, self.cand)
        cls = nb.classify(added, self.base, self.seg, self.ent, self.members, self.docs)
        self.assertEqual(cls[(B, 0)], 'previously_hot')        # 自己以前當過熱點
        self.assertEqual(cls[(C, 0)], 'previously_hot')
        self.assertEqual(cls[(A, 0)], 'view_of_removed_board')  # 同一片板的別張以前當過熱點
        self.assertEqual(cls[(A, 1)], 'new_seg0_board')
        self.assertEqual(cls[(B, 1)], 'new_seg0_board')
        self.assertEqual(cls[(G, 0)], 'new_other_colour')

    def test_view_of_currently_hot_board_is_not_new(self):
        A, B, C, G = self.keys
        ent, members = nb.entity_table([[(A, 1), (A, 2)]], self.base, self.base)
        cls = nb.classify([(A, 1)], self.base, self.seg, ent, members, [])
        self.assertEqual(cls[(A, 1)], 'view_of_current_hot_board')

    def test_compose_only_touches_kept_objects_and_audit_catches_extras(self):
        A, B, C, G = self.keys
        keep = [(A, 1), (G, 0)]
        new = nb.compose(self.base, self.cand, keep)
        nb.audit(self.base, new, keep)
        self.assertEqual(new[A][1]['label'], 'hotspot'); self.assertEqual(new[B][0]['label'], 'solar_panel')
        with self.assertRaisesRegex(ValueError, 'unexpected changes'):
            nb.audit(self.base, new, [(A, 1)])
        bad = nb.compose(self.base, self.cand, keep); bad[A][1] = box(50, 0, label='hotspot', reason='brand new sentence')
        with self.assertRaisesRegex(ValueError, 'combination'):
            nb.audit(self.base, bad, keep)

    def test_entity_index_must_still_point_at_same_module(self):
        A, B, C, G = self.keys
        moved = {k: [dict(o) for o in v] for k, v in self.base.items()}; moved[A][0] = box(300, 300)
        with self.assertRaisesRegex(ValueError, 'same module'):
            nb.entity_table([[(A, 0)]], self.base, moved)

    def test_own_output_and_other_subsets_are_not_history(self):
        A, B, C, G = self.keys
        mine = nb.compose(self.base, self.cand, [(A, 1), (G, 0)])
        self.assertTrue(nb.descendant(mine, self.base, self.cand))
        self.assertTrue(nb.descendant(self.base, self.base, self.cand))
        self.assertTrue(nb.descendant(self.cand, self.base, self.cand))
        other = {k: [dict(o) for o in v] for k, v in self.base.items()}; other[C][0] = box(0, 0, label='hotspot', reason='r2')
        self.assertFalse(nb.descendant(other, self.base, self.cand))   # 真正別的上傳仍算歷史

    def test_uploaded_descendant_still_counts_as_history(self):
        import tempfile, json as _json
        A, B, C, G = self.keys
        with tempfile.TemporaryDirectory() as t:
            up = Path(t); mine = nb.compose(self.base, self.cand, [(A, 1)])
            (up/'v50a_x').mkdir(); (up/'v50a_x'/'submission.json').write_text(_json.dumps(mine))
            old = {k: [dict(o) for o in v] for k, v in self.base.items()}; old[B][0] = box(0, 0, label='hotspot', reason='r9')  # 真正的舊上傳：成因句不同
            (up/'v9c').mkdir(); (up/'v9c'/'submission.json').write_text(_json.dumps(old))
            self.assertEqual([n for n, _ in nb.history(up, self.base, self.cand)], ['v9c'])
            self.assertEqual([n for n, _ in nb.history(up, self.base, self.cand, {'v50a_x'})], ['v50a_x', 'v9c'])
            docs = nb.history(up, self.base, self.cand, {'v50a_x'})
            self.assertEqual(nb.ever_hot(docs, self.base, (A, 1)), 'v50a_x')

    def test_additions_reject_anything_but_normal_to_hotspot(self):
        A, B, C, G = self.keys
        cand = {k: [dict(o) for o in v] for k, v in self.base.items()}; cand[A][2] = box(100, 0)
        with self.assertRaisesRegex(ValueError, 'pure add'):
            nb.additions(self.base, cand)


if __name__ == '__main__': unittest.main()
