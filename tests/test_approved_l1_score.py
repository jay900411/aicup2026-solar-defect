"""不讓同分的影格順序或大量重拍左右這把比較尺。"""
import importlib.util
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/seg0_blob'))

class Readout(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('approved_l1_score'),'缺少末輪、同分與軌跡等權的讀數')
        import approved_l1_score as s
        self.s=s
    def test_ranks_do_not_break_ties(self):
        self.assertEqual(self.s.rank2([2,1,3,2]),[5,2,8,5])
    def test_tied_boundary_is_an_interval(self):
        p=self.s.readout([3,2,2,1],[1,1,0,0],['a','b',None,None],2)
        self.assertAlmostEqual(p['ap'],.5+.5*2/3); self.assertEqual(p['top_range'],[1,2]);self.assertEqual(p['top_expected'],1.5)
        q=self.s.readout([2,3,1,2],[0,1,0,1],[None,'a',None,'b'],2);self.assertEqual(p['ap'],q['ap']);self.assertEqual(p['top_range'],q['top_range'])
    def test_repeated_hot_panel_is_not_three_independent_hits(self):
        p=self.s.readout([5,4,3,2,1],[1,1,1,0,1],['a','a','a',None,'b'],3);self.assertEqual(p['tracks'],2);self.assertAlmostEqual(p['track_ap'],.5+.5*(4/5));self.assertLess(p['track_ap'],p['ap'])
        q=self.s.readout([5,4],[0,0],[None,None],1);self.assertIsNone(q['ap']);self.assertIsNone(q['track_ap'])

if __name__=='__main__':unittest.main()
