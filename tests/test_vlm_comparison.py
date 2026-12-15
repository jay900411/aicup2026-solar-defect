"""原圖／jitter 索引與不同列順序不可污染模型對照。"""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from spkit import vlm_eval_guard as vg


def row(obj,label='solar_panel'):
    return {'key':'train/IR/image/train_0001.jpg','obj':str(obj),'label':label}


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.align=getattr(vg,'align_original_scores',None)
        self.assertTrue(callable(self.align),'缺少原圖與 jitter 的安全分數對齊')
        self.ref=[row(1,'hotspot'),row(0)]
        self.old=[row(0),row(1),row(2,'hotspot'),row(3,'hotspot')]

    def test_aligns_by_object_identity_and_excludes_jitter(self):
        values=self.align(self.ref,self.old,[.1,.99,.9,.01],manifest_indices=True)
        self.assertEqual(values,[.9,.1])

    def test_physical_object_one_is_not_mistaken_for_jitter(self):
        values=self.align(self.ref,[row(0),row(1,'hotspot')],[.2,.8])
        self.assertEqual(values,[.8,.2])

    def test_rejects_missing_duplicate_mislabeled_and_nonfinite_rows(self):
        for rows,values in [([row(0)],[.2]),([row(0),row(0)],[.2,.3]),
                            ([row(0),row(1)],[.2,.3]),([row(0),row(1,'hotspot')],[.2,float('nan')])]:
            with self.subTest(rows=rows,values=values),self.assertRaises(ValueError):
                self.align(self.ref,rows,values)

    def test_rejects_extra_rows_and_fractional_ids(self):
        with self.assertRaises(ValueError): self.align(self.ref,[row(0),row(1,'hotspot'),row(2)],[.2,.3,.4])
        with self.assertRaises(ValueError): self.align(self.ref,[row('0.5'),row(1,'hotspot')],[.2,.3])


if __name__=='__main__': unittest.main(verbosity=2)
