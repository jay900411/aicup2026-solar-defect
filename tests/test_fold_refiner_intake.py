"""#208：等量錯成員、空集合及真正的訓練／驗收入口；純標準函式庫。"""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

TOOLS = Path(__file__).resolve().parents[1] / 'tools/seg0_blob'
sys.path.insert(0,str(TOOLS))
from fold_refiner_source import validate_members
from build_fold_refiner import build_entry


def digest(ids):
    return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()


class FoldIntakeTests(unittest.TestCase):
    def setUp(self):
        self.groups={'a':'G01','b':'G04'}
        self.rows=[dict(idx='0',key='train/IR/image/a.jpg',frame='a',group='G01',obj='0',label='hotspot'),
                   dict(idx='1',key='train/IR/image/b.jpg',frame='b',group='G04',obj='0',label='solar_panel'),
                   dict(idx='2',key='synth/a/1/pos_V1',frame='sx1',group='EXT',obj='0',label='hotspot'),
                   dict(idx='3',key='synth/b/1/neg_blob',frame='sx2',group='EXT',obj='0',label='solar_panel')]
        self.f={'fold':'G04','train_idx':[0,2],'eval_original_idx':[1], 'train_idx_sha256':digest([0,2]),'eval_original_idx_sha256':digest([1]),
                'kept_rows':{'real':1,'synthetic':1},'dropped_rows':{'real':1,'synthetic':1},'train_frames':1,'held_frames':1}

    def test_true_fold_keeps_only_other_flight_and_its_synthetic(self):
        self.assertEqual(validate_members(self.rows,self.groups,'G04',self.f),[0,2])

    def test_index_counterexamples_rehash_even_the_wrong_set(self):
        for k,vals in [('train_idx',[0,3]),('train_idx',[]),('eval_original_idx',[0]),('train_idx',[False,2]),('train_idx',[2,0])]:
            with self.subTest(k=k,vals=vals):
                f=copy.deepcopy(self.f); f[k]=vals; f[k+'_sha256']=digest(vals)
                with self.assertRaisesRegex(ValueError,k): validate_members(self.rows,self.groups,'G04',f)

    def test_unrecognised_source_not_treated_as_train(self):
        self.rows[2]['key']='synth/unknown/1/pos_V1'
        with self.assertRaises(ValueError): validate_members(self.rows,self.groups,'G04',self.f)

    def test_construction_preserves_network_and_requires_real_sampler(self):
        base=(TOOLS/'gan_refine_2f.py').read_bytes(); rendered=build_entry(base)
        ast.parse(rendered); old=base.decode()
        self.assertEqual(rendered.split('class ResBlock',1)[1].split('iters = a.smoke',1)[0],old.split('class ResBlock',1)[1].split('iters = a.smoke',1)[0])
        self.assertNotIn('sim[:, 0]',rendered)
        self.assertIn('bi, xs_u8 = draw_source(S, a.bs)',rendered.split('for it in range(1, iters + 1):',1)[1])
        self.assertNotIn('load_state_dict(torch.load',rendered)
        with self.assertRaises(ValueError): build_entry(base+b'\n')


if __name__=='__main__': unittest.main()
