"""防止混合評估拿錯模型來源，或誤把 EO 的 top-1 限制套到 IR。"""
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from spkit import vlm_submission as vs


class MixedPolicyTests(unittest.TestCase):
    def setUp(self):
        self.select=getattr(vs,'select_mixed_vlm_scores',None)
        self.assertTrue(callable(self.select),'尚未提供分離 EO/IR 模型來源的選取行為')
        self.dets={'EO':{'eo':[{},{}],'eo_empty':[]},'IR':{'ir':[{}, {}, {}],'ir_empty':[]}}
        self.sources={
            'frozen':{'EO':{'eo':[{'obj':1,'p_det':.07},{'obj':0,'p_det':.05}]},
                      'IR':{'ir':[{'obj':i,'p_det':.0} for i in range(3)]}},
            'adapter':{'EO':{'eo':[{'obj':0,'p_det':.99},{'obj':1,'p_det':.01}]},
                       'IR':{'ir':[{'obj':2,'p_det':.49},{'obj':0,'p_det':.5},{'obj':1,'p_det':.9}]}}
        }

    def test_uses_frozen_eo_top1_and_adapter_ir_without_top1(self):
        eo,ir=self.select(self.dets,self.sources)
        self.assertEqual(eo,{'eo':[{'obj':0,'p_det':0.0},{'obj':1,'p_det':.07}],'eo_empty':[]})
        self.assertEqual(ir,{'ir':[{'obj':0,'p_det':.5},{'obj':1,'p_det':.9},{'obj':2,'p_det':0.0}],'ir_empty':[]})

    def test_does_not_mutate_inputs_and_handles_all_empty_ir(self):
        before=copy.deepcopy((self.dets,self.sources))
        self.select(self.dets,self.sources)
        self.assertEqual((self.dets,self.sources),before)
        self.dets['IR']={'ir_empty':[]}; self.sources['adapter']['IR']={}
        _,ir=self.select(self.dets,self.sources)
        self.assertEqual(ir,{'ir_empty':[]})

    def test_missing_adapter_ir_objects_fail_closed(self):
        self.sources['adapter']['IR']['ir'].pop()
        with self.assertRaises(ValueError): self.select(self.dets,self.sources)


if __name__=='__main__': unittest.main(verbosity=2)
