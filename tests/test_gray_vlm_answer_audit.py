"""只驗讀法；小例不是模型預測成績。"""
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))


class Audit(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('gray_vlm_answer_audit'), '缺少場測規則對應的留出讀數')
        from gray_vlm_answer_audit import tabulate
        self.read = tabulate
        # 同一編號兩個視角，另一編號一個視角，另有沒熱點的航次。
        self.truth = {'a': (1,'G04',1,'e'), 'b': (1,'G04',1,'e'), 'c': (1,'G04',1,'f'),
                      'd': (0,'G04',1,None), 'x': (0,'G08',4,None)}
        self.rows = [['a',1,2.],['b',1,0.],['c',1,-1.],['d',0,.1],['x',0,0.]]

    def test_real_operating_point_is_not_ranking_and_ties_are_normal(self):
        r = self.read(self.rows[::-1], self.truth)
        self.assertEqual({k:r['all'][k] for k in ('tp','fp','tn','fn','hot_ties','normal_ties')},
                         dict(tp=1,fp=1,tn=1,fn=2,hot_ties=1,normal_ties=1))
        self.assertEqual(r['all']['entity_recall'], .25)
        self.assertIsNone(r['by_flight']['G08']['entity_recall'])
        self.assertEqual(r['by_fold']['4']['tn'], 1)
        shifted = [[k,y,z+3] for k,y,z in self.rows]
        self.assertEqual(sorted(self.rows,key=lambda r:r[2]), [self.rows[i] for i in sorted(range(5),key=lambda i:shifted[i][2])])
        self.assertEqual(self.read(shifted,self.truth)['all']['tp'], 3)
        self.assertEqual(self.read(shifted,self.truth)['all']['fp'], 2)

    def test_wrong_same_count_id_or_label_nonfinite_scores_and_duplicate_rejected(self):
        for rows in ([self.rows[0],*self.rows[:-1]], [['else',0,1.],*self.rows[1:]], self.rows[:-1],
                     [['a',0,2.],*self.rows[1:]], [['a',1,float('nan')],*self.rows[1:]], [['a',True,2.],*self.rows[1:]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError): self.read(rows,self.truth)

    def test_no_remote_receipts_no_result_no_test_or_gpu(self):
        import os,subprocess,tempfile
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); res=subprocess.run([sys.executable,'-I','-B',str(Path(__file__).resolve().parents[1]/'tools/gray_vlm_answer_audit.py')],
                env={**os.environ,'SP_ROOT':d},text=True,capture_output=True)
            self.assertNotEqual(res.returncode,0); self.assertIn('comparison-recovery.json',res.stderr)
            self.assertNotIn('torch',res.stderr); self.assertEqual(list(p.iterdir()),[])


if __name__ == '__main__': unittest.main()
