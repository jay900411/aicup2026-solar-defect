"""先標記再產圖：條件進生成器；判別器的影像特徵不接收題目答案。這不是用於提交的分類器。"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm as sn
from local_pair_renderer import Generator as Base, Disc, bands, mean_pool

TYPES=('unknown','cells','substring','ring','one_side','two_sides','broken_ring','region_cell','glare','streak','no_added_lesion','shadow_only','bright_region')
PARENT=(-1,1,1,1,1,1,1,1,0,0,0,0,0)
CLASSES=('solar_panel','hotspot'); UNLABELLED=2

def tags(label,subtype):
    if label not in CLASSES or subtype not in TYPES:raise ValueError('unknown source annotation')
    y,t=CLASSES.index(label),TYPES.index(subtype)
    if t and PARENT[t]!=y: raise ValueError('class and source subtype disagree')
    return y,t

class LabelGenerator(Base):
    def __init__(self):
        super().__init__(); self.cls=nn.Embedding(3,24); self.typ=nn.Embedding(len(TYPES),32); self.label_film=nn.Sequential(nn.Linear(56,96),nn.SiLU(),nn.Linear(96,288+96))
        self.where=nn.Sequential(nn.Conv2d(2,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,48,3,padding=1)); self.bg=nn.Sequential(nn.Conv2d(144,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,1,3,padding=1))
        nn.init.normal_(self.bg[-1].weight,std=.004);nn.init.zeros_(self.bg[-1].bias)
    def forward(self,x,style,y,t,roi,valid):
        m,l,b,h=bands(x); c=self.label_film(torch.cat((self.cls(y),self.typ(t)),1));sp,hi=c.split((288,96),1); vg=valid.reshape(-1,1,1,1).to(x.dtype)
        f=self.e1(torch.cat((x,l,b*4,h*8,m),1))+vg*self.where(torch.cat((roi*vg,torch.ones_like(roi)*vg),1)); e=self.e2(f);v=self.e3(e);g,s=(self.film(style*self.scale)+sp).chunk(2,1)
        v=self.blocks(v*(1+.6*g.tanh()[:,:,None,None])+.6*s.tanh()[:,:,None,None]);background=F.interpolate(self.bg(v).tanh(),size=x.shape[-2:],mode='bilinear',align_corners=False)
        v=self.u2(torch.cat((F.interpolate(v,size=e.shape[-2:],mode='nearest'),e),1));v=self.u1(torch.cat((F.interpolate(v,size=f.shape[-2:],mode='nearest'),f),1));a,c=hi.chunk(2,1);v=v*(1+.4*a.tanh()[:,:,None,None])+.4*c.tanh()[:,:,None,None]
        p,gm,gh,extra=self.head(v).tanh().chunk(4,1); z=l+.22*mean_pool(p,13)+.22*mean_pool(background,9)+torch.exp(.55*gm)*b+torch.exp(.70*gh)*h+.12*(extra-mean_pool(extra,11));return torch.where(m.bool(),z.clamp(0,1),x)

class SemanticJudge(nn.Module):
    """同一張圖先產生兩種主類讀法和外觀 logits；之後才與來源的 coarse／fine 配對。"""
    def __init__(self):
        super().__init__()
        def layer(i,o):return nn.Sequential(sn(nn.Conv2d(i,o,4,2,1)),nn.GroupNorm(8,o),nn.LeakyReLU(.2))
        self.stem=layer(3,48);self.mid=layer(48,96);self.deep=nn.Sequential(layer(96,144),layer(144,192));self.att=nn.Sequential(sn(nn.Conv2d(96,48,3,padding=1)),nn.LeakyReLU(.2),sn(nn.Conv2d(48,1,1)))
        self.global_head=nn.Linear(192,2);self.shared=nn.Sequential(nn.Linear(192+96*2,192),nn.LayerNorm(192),nn.SiLU());self.coarse=nn.Linear(192,2);self.fine=nn.Linear(192,len(TYPES))
    def forward(self,x):
        _,_,b,h=bands(x);z=self.mid(self.stem(torch.cat((x*2-1,5*b,9*h),1))); glob=self.deep(z).mean((2,3));a=self.att(z); at=a.flatten(2).softmax(2);loc=(z.flatten(2)*at).sum(2); v=self.shared(torch.cat((glob,loc,z.amax((2,3))),1));return self.global_head(glob),self.coarse(v),self.fine(v),a

class Judges(nn.Module):
    def __init__(self):
        super().__init__();self.board=Disc();self.patch=Disc();self.semantic=SemanticJudge()

def semantic_losses(pred,y,t,roi,valid):
    glob,coarse,fine,att=pred; rows=torch.arange(len(y),device=y.device);cy=coarse[rows,y];cw=coarse[rows,1-y]; parent=torch.as_tensor(PARENT,device=y.device)
    loss_class=F.softplus(.15+cw-cy).mean(); known=t>0
    if known.any():
        yt=y[known];tt=t[known]; logits=fine[known].masked_fill(parent[None]!=yt[:,None],-1e4)
        loss_type=F.cross_entropy(logits,tt)
    else:loss_type=fine.sum()*0
    loc=F.interpolate(roi,size=att.shape[-2:],mode='area').flatten(1);mass=loc.sum(1);usable=valid.bool()&(mass>.03)&(mass<.75*loc.size(1)); loga=att.flatten(1).log_softmax(1)
    if usable.any():
        target=loc[usable]/mass[usable,None];loss_loc=F.kl_div(loga[usable],target,reduction='batchmean')
    else:loss_loc=att.sum()*0
    return F.cross_entropy(glob,y),loss_class,loss_type,loss_loc
