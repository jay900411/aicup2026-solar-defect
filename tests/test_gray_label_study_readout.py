"""精確誤報配額與成對比較，尤其是捨入剛過線／實際沒過以及同數錯成員。"""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import gray_label_study_readout as reader

class RankChecks(unittest.TestCase):

    def test_model_offsets_change_pooled_not_within_ranking(self):
        s={'na':10,'nb':10,'nc':0,'nd':0,'h1':11,'h2':.5};fs={k:(1 if k in ('na','nb','h1') else 2) for k in s}; ents={'h1':'A','h2':'B'}
        pooled=reader.measure(s,fs,ents,2,False);within=reader.measure(s,fs,ents,2,True)
        self.assertEqual(pooled['mean'],F(1,2));self.assertEqual(within['mean'],1)
        self.assertEqual(pooled['fp'][1],2); self.assertEqual(within['fp'],{1:F(1),2:F(1)})

    def test_uneven_fold_quota_ties_and_repeated_entity(self):
        s={'n1':1,'n2':0,'n3':0,'n4':0,'h1':1,'h2':0,'h3':2}; fs={'n1':1,'n2':2,'n3':2,'n4':2,'h1':1,'h2':1,'h3':2}; ents={'h1':'A','h2':'A','h3':'B'}
        m=reader.measure(s,fs,ents,2,True);self.assertEqual(m['fp'],{1:F(1,2),2:F(3,2)});self.assertEqual(m['entity'],{'A':F(1,4),'B':F(1)});self.assertEqual(m['mean'],F(5,8))

    def test_bad_or_missing_members_rejected(self):
        fs={'n':1,'h':1};es={'h':'E'}
        for s in ({'n':0,'other':1},{'n':float('nan'),'h':0},{'n':2}):
            with self.subTest(s=s),self.assertRaises(ValueError):reader.measure(s,fs,es,1,False)

    def test_exact_margin_alpha_and_direction(self):
        zeros={str(i):F() for i in range(6)}; hi=dict.fromkeys(zeros,F(1,10));almost=dict.fromkeys(zeros,F(2499,25000))
        self.assertTrue(reader.compare(hi,zeros,False)['meets']);self.assertFalse(reader.compare(hi,zeros,True)['meets']);self.assertFalse(reader.compare(almost,zeros,False)['meets'])
        self.assertFalse(reader.compare(zeros,hi,False)['meets']);zeros['z']=F(0);hi['z']=F(1,10)
        reverse=reader.compare(zeros,hi,True);self.assertTrue(reverse['meets']);self.assertEqual(reverse['minus'],7);self.assertEqual(reverse['p_exact'],'1/64')

    def test_mean_gain_with_significant_majority_loss_is_not_clear_improvement(self):
        a={i:F(int(i<4)) for i in range(30)};b={i:(F(0) if i<4 else F(1,1000)) for i in a}
        v=reader.compare(a,b,True);self.assertGreater(v['difference'],.1);self.assertLess(v['p'],1/60)
        self.assertFalse(v['meets'])

    def test_per_entity_prior_fractions_not_printed_average(self):
        x={'entity_caught':{'A':1/3,'B':1.},'normals_at_thr':3,'entity_recall':.6667}
        self.assertEqual(reader.prior_entities(x,{'A':2,'B':1}),{'A':F(1,3),'B':F(1)})

if __name__=='__main__':unittest.main()
