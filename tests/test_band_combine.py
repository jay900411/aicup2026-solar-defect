"""11/10 搭配量測用的選帶組合：合併互斥帶、取 VLM 排名區間（兩帶相減）、用 VLM 替其他帶把關，以及互斥檢查。"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

A = 'test/IR/image/a.jpg'; B = 'test/IR/image/b.jpg'; E = 'test/IR/image/empty.jpg'
SHAPE = {A: 3, B: 2, E: 0}


def pdet(chosen_pairs, shape=SHAPE):
    return {k: [{'obj': i, 'p_det': 1.0 if (k, i) in chosen_pairs else 0.0} for i in range(n)] for k, n in shape.items()}


def chosen(p):
    return {(k, r['obj']) for k, rows in p.items() for r in rows if r['p_det'] == 1.0}


class CombineTests(unittest.TestCase):
    def setUp(self):
        try:
            from spkit.ir_band_selection import assert_disjoint, count_pdet, difference_pdet, gate_pdet, union_pdet
        except ImportError:
            self.fail('缺少選帶組合功能（union／difference／gate／disjoint／count）')
        self.union, self.diff, self.gate = union_pdet, difference_pdet, gate_pdet
        self.disjoint, self.count = assert_disjoint, count_pdet

    def test_union_keeps_structure_and_combines_choices(self):
        out = self.union(pdet({(A, 0)}), pdet({(B, 1)}), pdet(set()))
        self.assertEqual(chosen(out), {(A, 0), (B, 1)})
        self.assertEqual([r['obj'] for r in out[A]], [0, 1, 2])
        self.assertEqual(out[E], [])
        self.assertTrue(all(r['p_det'] in (0.0, 1.0) for rows in out.values() for r in rows))

    def test_union_rejects_mismatched_images_or_objects(self):
        with self.assertRaises(ValueError):
            self.union(pdet({(A, 0)}), pdet(set(), {A: 3, B: 2}))
        with self.assertRaises(ValueError):
            self.union(pdet({(A, 0)}), pdet(set(), {A: 2, B: 2, E: 0}))
        bad = pdet(set()); bad[A][1]['obj'] = 2
        with self.assertRaises(ValueError):
            self.union(pdet({(A, 0)}), bad)

    def test_rejects_non_binary_values(self):
        bad = pdet(set()); bad[A][0]['p_det'] = 0.7
        with self.assertRaises(ValueError):
            self.union(pdet(set()), bad)
        with self.assertRaises(ValueError):
            self.count(bad)

    def test_difference_is_rank_window_and_requires_subset(self):
        top4 = pdet({(A, 0), (A, 1), (B, 0), (B, 1)}); top2 = pdet({(A, 0), (B, 1)})
        self.assertEqual(chosen(self.diff(top4, top2)), {(A, 1), (B, 0)})
        with self.assertRaises(ValueError):
            self.diff(top2, pdet({(A, 2)}))

    def test_gate_keeps_only_choices_vlm_agrees_with(self):
        band = pdet({(A, 0), (A, 1), (B, 0)})
        vlm = {A: [0.9, 0.5, 0.99], B: [0.4999, 1.0], E: []}
        self.assertEqual(chosen(self.gate(band, vlm, 0.5)), {(A, 0), (A, 1)})
        with self.assertRaises(ValueError):
            self.gate(band, {A: [0.9, 0.5], B: [0.1, 0.2], E: []}, 0.5)
        for t in (0.0, 1.5, float('nan')):
            with self.assertRaises(ValueError):
                self.gate(band, vlm, t)

    def test_disjoint_check_names_the_overlapping_pair(self):
        self.disjoint({'a': pdet({(A, 0)}), 'b': pdet({(B, 0)})})
        with self.assertRaisesRegex(ValueError, 'a.*c|c.*a'):
            self.disjoint({'a': pdet({(A, 0)}), 'b': pdet({(B, 0)}), 'c': pdet({(A, 0), (A, 2)})})

    def test_count(self):
        self.assertEqual(self.count(pdet({(A, 0), (B, 1)})), 2)
        self.assertEqual(self.count(pdet(set())), 0)

    def test_rank_window_from_vlm_band_caps(self):
        from spkit.ir_band_selection import select_vlm_band
        det = {A: [{}, {}, {}], B: [{}, {}], E: []}
        cls = {k: [{'obj': i, 'p_cls': [1.0, 0.0, 0.0]} for i in range(len(v))] for k, v in det.items()}
        rel = {k: [{'obj': i, 'p_rel': 0.0} for i in range(len(v))] for k, v in det.items()}
        vlm = {A: [0.9, 0.8, 0.95], B: [0.85, 0.99], E: []}
        colored = {A: True, B: True, E: True}
        top4, _ = select_vlm_band(det, cls, rel, colored, vlm, threshold=0.5, cap=4, min_size=1)
        top2, _ = select_vlm_band(det, cls, rel, colored, vlm, threshold=0.5, cap=2, min_size=1)
        self.assertEqual(chosen(top2), {(B, 1), (A, 2)})
        self.assertEqual(chosen(self.diff(top4, top2)), {(A, 0), (B, 0)})


if __name__ == '__main__':
    unittest.main(verbosity=2)
