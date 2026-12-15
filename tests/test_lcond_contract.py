"""在資料環境 --release 下驗真正條件網路與保存接口；這些控制不代替真圖審查。"""
import argparse,copy,json,pathlib,sys,tempfile,unittest
from pathlib import Path
p=argparse.ArgumentParser(add_help=False);p.add_argument('--release');a,rest=p.parse_known_args();sys.path.insert(0,str((Path(sys.executable).parents[2]/'code_releases'/a.release) if a.release else (Path(__file__).resolve().parents[1]/'tools/seg0_blob')))
import numpy as np,torch
from lcond_models import LabelGenerator,SemanticJudge,semantic_losses,tags,TYPES
from lcond_inputs import enc,sha,rowlabel
from lcond_train import write_labels

class CondContract(unittest.TestCase):
    def setUp(self):torch.manual_seed(71);torch.set_num_threads(2)
    def test_true_and_wrong_tag_use_same_pixels(self):
        j=SemanticJudge().eval();im=torch.rand(2,1,128,80,requires_grad=True); pred=j(im); y=torch.tensor([1,0]);t=torch.tensor([TYPES.index('one_side'),TYPES.index('glare')]);w=torch.zeros_like(im);w[:,:,52:68,28:44]=1;v=torch.ones(2,dtype=torch.bool);_,cl,ty,loc=semantic_losses(pred,y,t,w,v)
        self.assertGreater(float(torch.autograd.grad(cl+ty+loc,im)[0].abs().sum()),0)
        glob,c,f,att=pred; self.assertTrue(torch.equal(c[:,1]-c[:,0],-(c[:,0]-c[:,1])))
        no_t=semantic_losses(pred,y,torch.zeros_like(t),w,torch.zeros_like(v));self.assertEqual(float(no_t[2].detach()),0.);self.assertEqual(float(no_t[3].detach()),0.)
        with self.assertRaises(ValueError):tags('solar_panel','one_side')
    def test_swapping_subtype_reaches_generator_without_moving_pixels(self):
        g=LabelGenerator().eval();x=.15+.7*torch.rand(1,1,128,80);x[:,:,:3]=0;s=torch.tensor([[.5,.1,.07,.03]]); y=torch.tensor([1]);r=torch.zeros_like(x);r[:,:,60:70,35:45]=1;v=torch.tensor([True]);i,j=[torch.tensor([TYPES.index(k)]) for k in ('one_side','two_sides')]
        with torch.no_grad(): a,b=g(x,s,y,i,r,v),g(x,s,y,j,r,v)
        self.assertGreater((a-b).abs().mean().item(),1e-7);self.assertTrue(torch.equal(a[:,:,:3],x[:,:,:3]))
    def test_cannot_override_source_label_even_if_result_looks_hot(self):
        r=dict(id='base:8',label='solar_panel',subtype='glare',subtype_source='recipe',reason=None,source='synthetic',key='synth/f/1/neg_blob',frame='f',group='g',component='a',split='train');lab=rowlabel(r);q={'seq':0,'prelabel':lab,'label_hash':sha(enc(lab)),'source_view':'s61','source_pixel_sha256':'a','role':'staged_train'}
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);ims=np.full((1,128,80),240,np.uint8);out=write_labels(d,[r],[q],ims);self.assertEqual(out[0]['prelabel']['label'],'solar_panel');self.assertFalse(out[0]['downstream_released']);self.assertEqual(out[0]['image_sha256'],sha(ims[0].tobytes()))
            fake=copy.deepcopy(q);fake['prelabel']['label']='hotspot';fake['label_hash']=sha(enc(fake['prelabel']))
            with self.assertRaises(ValueError):write_labels(d,[r],[fake],ims)
if __name__=='__main__':unittest.main(argv=[sys.argv[0]]+rest)
