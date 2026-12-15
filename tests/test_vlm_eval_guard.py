"""評分來源閘門：禁止錯框、錯折或交換模型身分。"""
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from spkit.vlm_eval_guard import validate_evaluation_sources


def fixture():
    expected={'model':'Qwen/example','revision':'revision-a','fold':'A','evaluation_groups':['G04'],
              'ctx':2.0,'size':448,'prompts':{'EO':'eo question','IR':'ir question'}}
    hashes={'EO':'a'*64,'IR':'b'*64}; counts={'EO':3,'IR':4}
    frozen=dict(copy.deepcopy(expected),adapter=None,results={m:{'det_sha256':h,'rows':counts[m]} for m,h in hashes.items()})
    tuned=dict(copy.deepcopy(frozen),adapter='train_A/adapter')
    train={'model':expected['model'],'revision':expected['revision'],'fold':'A','held_out_groups':['G04'],
           'training_groups':['G01','G02'],'smoke_only':False,'completed_steps':10,
           'ctx':2.0,'size':448,'prompts':copy.deepcopy(expected['prompts'])}
    return dict(frozen=frozen,adapted=tuned,training=train,expected=expected,det_hashes=hashes,object_counts=counts)


class SourceTests(unittest.TestCase):
    def test_valid_pair_passes(self):
        self.assertIsNone(validate_evaluation_sources(**fixture()))

    def test_same_count_but_reordered_detection_fails(self):
        d=fixture(); d['adapted']['results']['EO']['det_sha256']='c'*64
        with self.assertRaisesRegex(ValueError,'det_sha256'): validate_evaluation_sources(**d)

    def test_swapped_model_directories_fail(self):
        d=fixture(); d['frozen'],d['adapted']=d['adapted'],d['frozen']
        with self.assertRaisesRegex(ValueError,'frozen'): validate_evaluation_sources(**d)

    def test_wrong_fold_revision_preprocessing_or_counts_fail(self):
        for field,value in [('fold','B'),('revision','wrong'),('ctx',1.0),('size',224),('prompts',{'EO':'changed'}),('evaluation_groups',['G01'])]:
            d=fixture(); d['adapted'][field]=value
            with self.subTest(field=field), self.assertRaises(ValueError): validate_evaluation_sources(**d)
        d=fixture(); d['frozen']['results']['EO']['rows']=2
        with self.assertRaises(ValueError): validate_evaluation_sources(**d)

    def test_training_leakage_smoke_or_unfinished_training_fail(self):
        for field,value in [('training_groups',['G04']),('smoke_only',True),('completed_steps',0),('fold','B')]:
            d=fixture(); d['training'][field]=value
            with self.subTest(field=field), self.assertRaises(ValueError): validate_evaluation_sources(**d)


if __name__=='__main__': unittest.main(verbosity=2)
