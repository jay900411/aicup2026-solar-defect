"""量測段 0 公開比例用的檔案（11/17）：在指定影格裡，每張隨機拿掉同一比例 r 的正常框（solar_panel），其他物件（熱點、裂縫、
成因句）和其他影格完全不動；同一個種子結果相同。只用合成資料。執行：python -m unittest tests.test_drop_normals"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

from spkit.probe import drop_normals  # noqa: E402


def _obj(label, x, reason=None):
    o = {'label': label, 'points': [[x, 0], [x + 1, 0], [x + 1, 1], [x, 1]]}
    if reason is not None:
        o['reason'] = reason
    return o


def _sub():
    return {'test/IR/image/a.jpg': [_obj('solar_panel', i) for i in range(10)] + [_obj('hotspot', 50, 'r1')],
            'test/IR/image/b.jpg': [_obj('solar_panel', i) for i in range(5)],
            'test/IR/image/c.jpg': [_obj('solar_panel', i) for i in range(8)],
            'test/EO/image/a.jpg': [_obj('solar_panel', i) for i in range(4)] + [_obj('crack', 9, 'r2')]}


class TestDropNormals(unittest.TestCase):
    def test_removes_rounded_fraction_per_target_frame_only_solar_panel(self):
        base = _sub()
        new, removed = drop_normals(base, ['test/IR/image/a.jpg', 'test/IR/image/b.jpg'], 0.2, seed=0)
        self.assertEqual(len(new['test/IR/image/a.jpg']), 9)  # 10 個正常框拿掉 round(2.0)=2 個，熱點留著
        self.assertEqual(len(new['test/IR/image/b.jpg']), 4)  # 5 個拿掉 round(1.0)=1 個
        self.assertEqual(sum(o['label'] == 'hotspot' for o in new['test/IR/image/a.jpg']), 1)
        self.assertEqual(new['test/IR/image/c.jpg'], base['test/IR/image/c.jpg'])
        self.assertEqual(new['test/EO/image/a.jpg'], base['test/EO/image/a.jpg'])
        self.assertEqual(len(removed), 3)
        self.assertTrue(all(base[k][i]['label'] == 'solar_panel' for k, i in removed))

    def test_remaining_objects_keep_order_and_content(self):
        base = _sub()
        new, removed = drop_normals(base, ['test/IR/image/a.jpg'], 0.3, seed=1)
        gone = {i for k, i in removed if k == 'test/IR/image/a.jpg'}
        kept = [o for i, o in enumerate(base['test/IR/image/a.jpg']) if i not in gone]
        self.assertEqual(new['test/IR/image/a.jpg'], kept)
        self.assertEqual(new['test/IR/image/a.jpg'][-1].get('reason'), 'r1')

    def test_deterministic_and_seed_dependent(self):
        r1 = drop_normals(_sub(), ['test/IR/image/a.jpg', 'test/IR/image/c.jpg'], 0.4, seed=7)[1]
        r2 = drop_normals(_sub(), ['test/IR/image/a.jpg', 'test/IR/image/c.jpg'], 0.4, seed=7)[1]
        r3 = drop_normals(_sub(), ['test/IR/image/a.jpg', 'test/IR/image/c.jpg'], 0.4, seed=8)[1]
        self.assertEqual(r1, r2)
        self.assertNotEqual(r1, r3)

    def test_base_not_mutated_and_bad_inputs_rejected(self):
        base = _sub(); before = repr(base)
        drop_normals(base, ['test/IR/image/a.jpg'], 0.2, seed=0)
        self.assertEqual(repr(base), before)
        with self.assertRaises(ValueError):
            drop_normals(base, ['test/IR/image/zzz.jpg'], 0.2, seed=0)
        with self.assertRaises(ValueError):
            drop_normals(base, ['test/IR/image/a.jpg'], 1.5, seed=0)


if __name__ == "__main__":
    unittest.main()
