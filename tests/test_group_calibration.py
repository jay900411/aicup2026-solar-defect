"""保留群組不得影響門檻，且不能拆散相同模型分數。"""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from spkit import vlm_eval_guard as vg


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.fit=getattr(vg,'fit_group_threshold',None)
        self.assertTrue(callable(self.fit),'缺少先排除保留群組的校準行為')

    def test_holdout_labels_and_scores_cannot_change_threshold(self):
        y=[True,False,True,False,True]; p=[.9,.8,.7,.6,.99]; g=['G01']*4+['G04']
        result=self.fit(y,p,g,{'G04'})
        self.assertEqual(result['threshold'],.7)
        self.assertAlmostEqual(result['training_f1'],.8)
        self.assertEqual(result['training_groups'],['G01'])
        self.assertEqual(result['training_rows'],4)
        y[-1]=False; p[-1]=.01
        self.assertEqual(self.fit(y,p,g,{'G04'}),result)

    def test_equal_scores_are_included_as_a_whole(self):
        r=self.fit([True,False],[.8,.8],['G01','G01'],{'G04'})
        self.assertEqual(r['threshold'],.8)
        self.assertAlmostEqual(r['training_f1'],2/3)
        self.assertEqual((r['training_tp'],r['training_fp']),(1,1))

    def test_f1_ties_choose_higher_threshold(self):
        r=self.fit([True,False,False,True],[.9,.8,.7,.6],['G01']*4,{'G04'})
        self.assertEqual(r['threshold'],.9)
        self.assertEqual((r['training_tp'],r['training_fp'],r['training_fn']),(1,0,1))

    def test_missing_positive_empty_training_or_invalid_values_fail(self):
        for y,p,g in [([False],[.8],['G01']),([True],[.8],['G04']),
                      ([True],[float('nan')],['G01']),([True],[1.2],['G01']),
                      ([True,False],[.8],['G01','G01'])]:
            with self.subTest(y=y,p=p,g=g),self.assertRaises(ValueError): self.fit(y,p,g,{'G04'})


if __name__=='__main__': unittest.main(verbosity=2)
