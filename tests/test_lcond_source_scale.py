"""資料擴量與實際批次索引：多樣性與類別比例分開驗。"""
import importlib.util
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/seg0_blob'))

class Scale(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('lcond_source_scale'),'缺少完整合格池與平衡批次入口')
        import lcond_source_scale as mod
        self.m=mod
    def test_originals_preserved_no_sixteen_cap_no_holdouts(self):
        row=lambda i,sp='train',src='synthetic':dict(id=str(i),split=sp,source=src,group='G04' if sp=='hold_g04' else 'G01',component=sp,frame=sp+str(i),label='hotspot',subtype='cells')
        rows=[row(i) for i in range(23)]+[row(23,'hold_g04'),row(24,'review'),row(25,src='official')]; old=[{'prelabel':{'id':'25'},'source_view':'native','role':'staged_train'},{'prelabel':{'id':'0'},'source_view':'s61','role':'staged_train'},{'prelabel':{'id':'24'},'role':'core'}]; ids=self.m.cohort(rows,old,{'22'});self.assertEqual(ids[:2],[('25','native'),('0','s61')]);self.assertEqual({x for x,v in ids},set(map(str,range(22)))|{'25'});self.assertEqual(len(ids),23)
        with self.assertRaises(ValueError):self.m.cohort(rows,old,{'25'})
        with self.assertRaises(ValueError):self.m.cohort(rows+[{**row(26),'component':'review'}],old,{'22'})
    def test_batches_have_the_same_real_examples_and_no_repeated_source(self):
        banks=[list(range(50)),list(range(50,115)),list(range(115,155)),list(range(155,200))];keys=[str(i) for i in range(200)];keys[116]=keys[0];keys[156]=keys[55]
        small=[*banks[:2],banks[2][:22],banks[3][:20]]; a=list(self.m.batches(banks,keys,0,60,4));b=list(self.m.batches(small,keys,0,60,4));self.assertEqual(a,list(self.m.batches(banks,keys,0,60,4)));self.assertNotEqual(a,list(self.m.batches(banks,keys,1,60,4)))
        for x,y in zip(a,b,strict=True):
            self.assertEqual(len({keys[i] for i in x}),16);self.assertEqual([sum(i in pool for i in x) for pool in banks],[4]*4); self.assertEqual([i for i in x if i<115],[i for i in y if i<115]);self.assertEqual(len({keys[i] for i in y}),16)
        self.assertEqual(set(i for pack in a for i in pack),set(range(200)))
        with self.assertRaises(ValueError):list(self.m.batches([[],*banks[1:]],keys,0,2,4))

if __name__=='__main__':unittest.main()
