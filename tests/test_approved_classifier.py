"""分類訓練的授權必須依來源與角色，不是看個數或看判別結果。"""
import importlib.util
import sys
import unittest
from pathlib import Path
D = Path(__file__).resolve().parents[1]/'tools/seg0_blob'
sys.path.insert(0, str(D))


class ApprovalTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('approved_l1_classifier'), '缺少限定來源／角色的分類資料入口')
        from approved_l1_classifier import selected
        self.choose = selected
        self.plan = [dict(seq=i, prelabel={'id':str(i), 'split':('review' if i==0 else 'train'), 'label':'solar_panel'},role=('core' if i==0 else 'staged_train'),label_hash='x'+str(i),source_pixel_sha256='p'+str(i),source_view='s61') for i in range(3)]
        self.labels = [dict(source_id=r['prelabel']['id'],source_split=r['prelabel']['split'],label=r['prelabel']['label'],role=r['role'],frozen_label_sha256=r['label_hash'],source_pixels_sha256=r['source_pixel_sha256'],source_view='s61',image='images/%04d.png'%i) for i,r in enumerate(self.plan)]

    def test_only_training_role_and_original_label(self):
        self.assertEqual(self.choose(self.plan,self.labels),[1,2])
        for field,value in [('source_id','0'),('role','core'),('label','hotspot'),('source_split','dev'),('image','images/0000.png'),('source_pixels_sha256','other')]:
            bad=[dict(v) for v in self.labels];bad[1][field]=value
            with self.subTest(field=field), self.assertRaises(ValueError):self.choose(self.plan,bad)

    def test_same_count_swap_empty_and_duplicates_rejected(self):
        with self.assertRaises(ValueError):self.choose(self.plan,[self.labels[1],self.labels[0],self.labels[2]])
        with self.assertRaises(ValueError):self.choose([],[])
        p=[dict(v,prelabel=dict(v['prelabel'])) for v in self.plan];l=[dict(v) for v in self.labels];p[2]['prelabel']['id']='1';l[2]['source_id']='1'
        with self.assertRaises(ValueError):self.choose(p,l)

if __name__=='__main__':unittest.main()
