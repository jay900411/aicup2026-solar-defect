"""在含 PyTorch 的專案環境跑；--release 指向已封裝的同版程式。只用人造小圖，不能替代最終目視。"""
import argparse,pathlib,sys,unittest
from pathlib import Path
import torch
p=argparse.ArgumentParser(add_help=False);p.add_argument('--release'); arg,left=p.parse_known_args()
if arg.release: sys.path.insert(0,str(Path(sys.executable).parents[2]/'code_releases'/arg.release))
else: sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/seg0_blob'))
from local_pair_renderer import bands,corrupt,summary,fit_styles,style_for,local_windows,Generator


class LocalPairs(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(527);torch.set_num_threads(2)
        self.x=.1+.8*torch.rand(3,1,128,80); self.x[:,:,:2]=0; self.x[:,:,:,-2:]=8/255

    def test_signed_bands_recompose_and_zero_intervention(self):
        x=self.x;m,low,mid,high=bands(x);torch.testing.assert_close(low+mid+high,x,atol=1e-6,rtol=0.)
        ref=summary(bands(1-x));self.assertTrue(torch.equal(corrupt(x,ref,0.),x)); z=corrupt(x,ref,.8);self.assertTrue(torch.equal(z[~m.bool()],x[~m.bool()]));self.assertGreater((z-x).abs().mean().item(),1e-4)

    def test_same_source_same_real_summary_even_in_different_batch(self):
        src=torch.rand(640,4);real=torch.rand(900,4); b=fit_styles(src,real); x=src[[3,72,190,247]]; y=style_for(x,b)
        self.assertTrue(torch.equal(y,torch.cat([style_for(i[None],b) for i in x]))); self.assertTrue(torch.equal(style_for(x.flip(0),b).flip(0),y))
        for v in y: self.assertTrue((real==v).all(1).any().item())

    def test_local_pixels_not_detached_and_black_unmodified(self):
        x=self.x.clone().requires_grad_(); w=local_windows(x);self.assertEqual(tuple(w.shape),(6,1,32,32));w.sum().backward();self.assertGreater(x.grad.abs().sum().item(),0.)
        g=Generator().eval(); style=summary(bands(x.detach())).requires_grad_(); y=g(x.detach(),style);self.assertEqual(y.shape,x.shape); self.assertTrue(torch.equal(y[x<=8/255],x.detach()[x<=8/255]));y.mean().backward(); self.assertGreater(style.grad.abs().sum().item(),0.)

if __name__=='__main__':unittest.main(argv=[sys.argv[0]]+left)
