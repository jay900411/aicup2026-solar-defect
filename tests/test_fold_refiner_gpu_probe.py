"""小批次收據不能靠退出碼、損失變動、或一次 lr=0 的 step 冒充訓練。"""
import copy
from pathlib import Path
import sys
import unittest

TOOLS=Path(__file__).resolve().parents[1]/'tools/seg0_blob'; sys.path.insert(0,str(TOOLS))
from fold_refiner_gpu_probe import NAMES,lines_of,verify_steps
from build_fold_refiner import build_entry


class GPUProbeReceipt(unittest.TestCase):
    def setUp(self):
        self.rows=[]
        for i,lr in enumerate((.0002,.0002,.0001,0.),1):
            self.rows.append({'step':i,'lr':lr,'loss_g':1.0,'loss_d':2.0,'seconds':.1,'ema_equal':True,
                              'parameters':{n:{'changed':3 if lr else 0,'delta_max':.0001 if lr else 0.} for n in NAMES}})

    def test_real_change_and_zero_lr_control(self):
        verify_steps(self.rows)
        for step,k,x in [(0,'generator_out',{'changed':0,'delta_max':0.}),(3,'discriminator',{'changed':1,'delta_max':.01}),(2,'projection',{'changed':3,'delta_max':float('nan')})]:
            with self.subTest(step=step,k=k):
                bad=copy.deepcopy(self.rows); bad[step]['parameters'][k]=x
                with self.assertRaises(ValueError): verify_steps(bad)

    def test_loss_and_ema_controls(self):
        for field,val in [('loss_g',float('nan')),('ema_equal',False),('seconds',0),('lr',0.)]:
            with self.subTest(field=field):
                bad=copy.deepcopy(self.rows); bad[0][field]=val
                with self.assertRaises(ValueError): verify_steps(bad)

    def test_trace_boundaries_on_unchanged_entry(self):
        s=build_entry((TOOLS/'gan_refine_2f.py').read_bytes()); self.assertEqual(list(lines_of(s).values()),['init','begin','after','stop'])
        with self.assertRaises(ValueError): lines_of(s.replace('torch.save(G_ema.state_dict()', 'some_other_save(G_ema.state_dict()'))


if __name__=='__main__': unittest.main()
