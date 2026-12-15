"""G04 局部成對產圖試作。只訓練新的產圖器；訓練階段不讀任何舊精修成品／權重。
部署時本檔與已驗收的來源隔離、資源量測模組放在同一個新目錄。--probe 做小批量真更新；--train 做固定 4096 步。
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm

sys.path.insert(0,str(Path(__file__).resolve().parent))
from fold_refiner_source import bind_source
from fold_refiner_gpu_probe import card,process_memory

ROOT=Path(sys.executable).parents[2]
AREA=ROOT/'runs/research_20261202/local_pair_R1b'
TARGET_WITNESS='7974939a51d3cf844e9d6e96a640cad31f6bcf3bc7b87ba7a65a61704c632935'
RECEIPT=ROOT/'runs/research_20261202/paired_source_folds_G01_G02_G03_G04_v1.json'
REVIEW_IDS=(56894,60882,57157,61176,58981,58158,56402,61605)  # 已審圖的原始來源，不是 g1 成品。
EXPECTED_TYPES=('pos_cells','pos_V1','pos_substring','pos_V2','neg_V2','neg_streak','neg_blob','neg_V2')
STEPS=4096; BATCH=8; SEED=70411

def need(x,m):
    if not x: raise ValueError(m)

def read(p): return json.loads(p.read_bytes())
def digest(b): return hashlib.sha256(b).hexdigest()
def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write_new(p,x):
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,sort_keys=True)

def mean_pool(x,k):return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)

def bands(x,mask=None):
    m=(x>8/255).to(x.dtype) if mask is None else mask
    def low(k):
        den=mean_pool(m,k); return torch.where(den>0,mean_pool(x*m,k)/den.clamp_min(1e-5),x)
    l5,l21=low(5),low(21)
    return m,l21,l5-l21,x-l5

def summary(parts):
    m,l,b,h=parts; den=m.sum((2,3)).clamp_min(1); avg=lambda z:(z*m).sum((2,3))/den
    mu=avg(l); rms=lambda z:(avg(z.square())+1e-6).sqrt()
    return torch.cat((mu,rms(l-mu[:,:,None,None]),rms(b),rms(h)),dim=1)

def to_img(x):return x.float()[:,None]/255

def corrupt(y,source_style,alpha):
    # 配對監督的答案是同一張未改動的真實影像。只借四個統計量，空間圖樣來自 y。
    m,l,b,h=bands(y); v=summary((m,l,b,h)); gains=(source_style[:,1:]/v[:,1:]).clamp(.35,2.8)[:,:,None,None]
    z=source_style[:,:1,None,None]+(l-v[:,:1,None,None])*gains[:,:1]+b*gains[:,1:2]+h*gains[:,2:3]
    return torch.where(m.bool(),(y+alpha*(z.clamp(10/255,1)-y)).clamp(0,1),y)

class Block(nn.Module):
    def __init__(self,n):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(n,n,3,padding=1,padding_mode='reflect'),nn.GroupNorm(8,n),nn.SiLU(),nn.Conv2d(n,n,3,padding=1,padding_mode='reflect'),nn.GroupNorm(8,n))
    def forward(self,x):return x+.35*self.net(x)

def enc(i,o,stride=1):return nn.Sequential(nn.Conv2d(i,o,3,stride,1,padding_mode='reflect'),nn.GroupNorm(8,o),nn.SiLU())

class Generator(nn.Module):
    def __init__(self):
        super().__init__(); self.e1=enc(5,48); self.e2=enc(48,96,2); self.e3=enc(96,144,2); self.blocks=nn.Sequential(*[Block(144) for _ in range(4)])
        self.film=nn.Sequential(nn.Linear(4,96),nn.SiLU(),nn.Linear(96,288)); self.u2=enc(240,96); self.u1=enc(144,48); self.head=nn.Conv2d(48,4,3,padding=1,padding_mode='reflect')
        nn.init.normal_(self.head.weight,std=.003); nn.init.zeros_(self.head.bias); self.register_buffer('scale',torch.tensor([2.,5.,14.,22.]))
    def forward(self,x,style):
        m,l,b,h=bands(x); f=self.e1(torch.cat((x,l,b*4,h*8,m),1)); e=self.e2(f); v=self.e3(e); g,t=self.film(style*self.scale).chunk(2,1)
        v=self.blocks(v*(1+.6*g.tanh()[:,:,None,None])+.6*t.tanh()[:,:,None,None]); v=self.u2(torch.cat((F.interpolate(v,size=e.shape[-2:],mode='nearest'),e),1)); v=self.u1(torch.cat((F.interpolate(v,size=f.shape[-2:],mode='nearest'),f),1))
        p,gm,gh,extra=self.head(v).tanh().chunk(4,1)
        # 不先抹平再重畫局部：中／高頻沿原座標通過，另學局部形狀與質感的修正。
        z=l+.32*mean_pool(p,15)+torch.exp(.55*gm)*b+torch.exp(.70*gh)*h+.10*(extra-mean_pool(extra,11))
        return torch.where(m.bool(),z.clamp(0,1),x)

class Disc(nn.Module):
    def __init__(self):
        super().__init__(); ls=[]; cin=1
        for co in (32,64,96): ls.extend([spectral_norm(nn.Conv2d(cin,co,4,2,1)),nn.LeakyReLU(.2)]); cin=co
        ls.append(spectral_norm(nn.Conv2d(cin,1,3,padding=1))); self.net=nn.Sequential(*ls)
    def forward(self,x):return self.net(x*2-1)

def local_windows(x):
    # 32×32 視窗覆蓋到四條邊；選擇器不提供標籤，也不用真實測試的熱點預測。
    u=F.unfold(x,32,stride=(24,16)).transpose(1,2); n,w,px=u.shape
    with torch.no_grad():
        m,l,b,h=bands(x.detach()); signal=(b.abs()+h.abs())*m
        mag=F.avg_pool2d(signal,32,stride=(24,16)).flatten(1); top=mag.topk(5,dim=1).indices
        ii=torch.arange(n,device=x.device); hi=top[ii,torch.randint(5,(n,),device=x.device)]; un=torch.randint(w,(n,),device=x.device)
    return torch.cat((u[ii,hi],u[ii,un]),0).reshape(2*n,1,32,32)

def local_sign_penalty(x,y):
    m,_,b,h=bands(x); _,_,by,hy=bands(y,m)
    def term(a,v):
        a=a.detach(); weight=m*(a.abs()>.008); den=(weight*a.abs()).sum((1,2,3)).clamp_min(1.)
        return ((F.relu(.65*a.abs()-a.sign()*v)*weight).sum((1,2,3))/den).mean()
    return .5*(term(b,by)+term(h,hy))

@torch.no_grad()
def fit_styles(source,target):
    # 16 個亮度名次區間，各按局部對比分 4 區；每格取真正的一張實拍的四個統計量，不複製任何空間像素。
    order_s=source[:,0].argsort(); order_t=target[:,0].argsort(); src_bins=torch.tensor_split(order_s,16); tar_bins=torch.tensor_split(order_t,16)
    cuts=torch.stack([source[ix[-1],0] for ix in src_bins[:-1]]); detail=[]; table=[]; mul=source.new_tensor([2.,5.,14.,22.])
    for ix,iy in zip(src_bins,tar_bins,strict=True):
        a=source[ix,2:].sum(1).sort().values; detail.append(torch.stack([v[-1] for v in torch.tensor_split(a,4)[:-1]])); sub=target[iy]; sub=sub[sub[:,2:].sum(1).argsort()]; choices=[]
        for cell in torch.tensor_split(sub,4):
            mid=cell.median(0).values; choices.append(cell[((cell-mid).abs()*mul).sum(1).argmin()])
        table.append(torch.stack(choices))
    return cuts.contiguous(),torch.stack(detail),torch.stack(table)

@torch.no_grad()
def style_for(values,bank):
    cuts,detail,tab=bank; b=torch.searchsorted(cuts,values[:,0].contiguous(),right=False); k=(values[:,2:].sum(1,keepdim=True)>detail[b]).sum(1); return tab[b,k]

def checked_pools():
    S0,syn0,hot0,ids,_,receipt=bind_source(ROOT,'G04',RECEIPT,'cpu'); base=ROOT/'runs/synth_keep/aicup_synth/merged2f_s61'
    rows=table(base/'manifest_IR.csv'); frame=lambda r:r['key'].split('/')[1] if r['group']=='EXT' else r['frame']
    need(tuple(rows[i]['key'].split('/')[-1] for i in REVIEW_IDS)==EXPECTED_TYPES,'review sources changed')
    blocked={frame(rows[i]) for i in REVIEW_IDS}; need(len(blocked)==8,'duplicate review donors'); keep=np.array([frame(rows[int(i)]) not in blocked for i in ids],bool)
    rev=[int(np.flatnonzero(ids==i).item()) for i in REVIEW_IDS]; V=S0[rev].clone(); ix=np.flatnonzero(keep); S=S0[ix].contiguous(); del S0
    syn,hot=syn0[keep],hot0[keep]; parts=[np.flatnonzero(z) for z in (syn&hot,syn&~hot,~syn&hot,~syn&~hot)]; need(all(len(p)>0 for p in parts) and not (set(REVIEW_IDS)&set(ids[keep].tolist())),'source leak')
    segfile=ROOT/'code_releases/fold208-7c0986985dac/seg0_frames.json'; need(digest(segfile.read_bytes())=='9354b598aed6a165f4c14e5951040101d497a1797c70c62aa2d955e1e39d4b6f','wrong target frame list')
    seg=set(read(segfile)); tdir=ROOT/'runs/submit/v5c/crops_ir'; tr=[r for r in table(tdir/'manifest_IR.csv') if Path(r['key']).stem in seg]; frames=sorted({Path(r['key']).stem for r in tr}); held=set(np.random.default_rng(12345).choice(frames,len(frames)//5,replace=False).tolist()); ti=[int(r['idx']) for r in tr if Path(r['key']).stem not in held]; hi=[int(r['idx']) for r in tr if Path(r['key']).stem in held]
    need(len(ti)==11730 and len(hi)==2835 and set(ti).isdisjoint(hi),'target partition mismatch'); ar=np.load(tdir/'crops_IR.npy',mmap_mode='r',allow_pickle=False); rt=torch.from_numpy(np.ascontiguousarray(ar[ti,0])); rh=torch.from_numpy(np.ascontiguousarray(ar[hi,0]))
    proof=ROOT/'runs/research_20261202/local_target_pixels_v1.json'; need(digest(proof.read_bytes())==TARGET_WITNESS,'unregistered target witness'); w=read(proof)
    need(digest((tdir/'manifest_IR.csv').read_bytes())==w['manifest_sha256'] and w['cross_group_swap_rejected'] is True,'target manifest or swap witness mismatch')
    for key,val in [('train',rt),('hold',rh)]:need(digest(memoryview(val.numpy()))==w['pixels_sha256'][key] and len(val)==w['counts'][key],'target tensor differs from full independent recut: '+key)
    return S,parts,rt,rh,V,{'target_witness':TARGET_WITNESS,'base_intake':receipt['source_tensor_sha256'],'source_n':len(S),'source_rows_hash':digest(ids[keep].astype('<i8').tobytes()),'excluded_donor_rows':int((~keep).sum()),'excluded_donor_frames':len(blocked),'groups_n':[len(p) for p in parts],'target_train':len(ti),'target_hold':len(hi),'review_source_pixel_hashes':[digest(v.numpy().tobytes()) for v in V], 'rejected_outputs_used':False}

def run(probe,bs):
    assert bs in ((1,8) if probe else (8,)); d=AREA/(f'probe_b{bs}' if probe else 'candidate'); need(not d.exists(),'destination exists')
    if bs==8 or not probe:
        prev=read(AREA/('probe_b1' if probe else 'probe_b8')/'checked.json'); need(prev['pass'] and prev['batch']==(1 if probe else 8),'real smaller probe missing')
    threshold=4096 if bs==1 else max(5000,2048+2*math.ceil(prev['dedicated_sampled_max']/2**20)); need(card()['free_mib']>=threshold,'insufficient preflight GPU memory')
    import shutil
    need(shutil.disk_usage(ROOT).free>=3*2**30,'insufficient data disk'); torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    s,parts,rt,rh,V,data=checked_pools(); d.mkdir(parents=True,exist_ok=False); write_new(d/'inputs.json',data); torch.cuda.reset_peak_memory_stats(); s=s.cuda(); rt=rt.cuda(); V=V.cuda(); pool=[torch.tensor(p,dtype=torch.long,device='cuda') for p in parts]
    from copy import deepcopy
    G=Generator().cuda(); ema=deepcopy(G).eval().requires_grad_(False); dg=Disc().cuda(); dl=Disc().cuda(); D=nn.ModuleList([dg,dl]); og=torch.optim.Adam(G.parameters(),lr=.0002,betas=(.5,.999)); od=torch.optim.Adam(D.parameters(),lr=.0002,betas=(.5,.999))
    def gpu_check():
        g=process_memory(); free=card()['free_mib']; need(g['shared_bytes']<=512*2**20 and free>=1024,'resource guard'); return {**g,'free_mib':free}
    m0=gpu_check(); samples=[m0]; start=time.monotonic(); nstep=4 if probe else STEPS
    def draw(step,n):
        which=(np.arange(n)+step)%4; idx=torch.cat([p[torch.randint(len(p),(int((which==j).sum()),),device='cuda')] for j,p in enumerate(pool)])
        return to_img(s[idx]),to_img(rt[torch.randint(len(rt),(n,),device='cuda')])
    hot0=G.head.weight.detach().cpu().clone(); d0=dl.net[0].weight_orig.detach().cpu().clone(); dg0=dg.net[0].weight_orig.detach().cpu().clone(); first_change=None; drift=0
    def ordered(x):return x[summary(bands(x))[:,0].argsort()]
    rng=np.random.default_rng(SEED+1); calib=np.concatenate([rng.choice(p,512,replace=len(p)<512) for p in parts]); hs=rng.choice(len(rh),512,replace=False)
    def styles(u):return torch.cat([summary(bands(to_img(b.cuda()))) for b in u.split(32)])
    with torch.no_grad():
        sc=styles(s[torch.from_numpy(calib).cuda()]); rc=styles(rt); bank=fit_styles(sc,rc); v0=sc[:8]; need(torch.equal(style_for(v0,bank),torch.cat([style_for(v[None],bank) for v in v0])),'conditioning depends on batch composition')
        np.savez(d/'style_bank.npz',cuts=bank[0].cpu().numpy(),detail=bank[1].cpu().numpy(),table=bank[2].cpu().numpy())
        eval_styles=np.stack([np.arange(j*512,(j+1)*512)[rng.choice(512,128,replace=False)] for j in range(4)],axis=1).ravel(); need(np.bincount(eval_styles//512,minlength=4).tolist()==[128]*4,'unbalanced test conditions')
        write_new(d/'condition_map.json',{'definition':'same masked brightness/texture bins and real medoid during source training and preview','style_witness_sha256':digest(bank[2].cpu().numpy().tobytes()),'heldout_styles_per_group':[128]*4})
        a,b=draw(0,8); sa=summary(bands(a)); sb=summary(bands(b)); need(float((corrupt(b,sa,0.)-b).abs().max())<1e-6,'zero perturbation not identity'); cc=corrupt(b,sa,.85); drift=float((cc-b).abs().mean()*255); need(drift>.5 and torch.equal(cc[b<=8/255],b[b<=8/255]),'paired corruption invalid')
        light_same=(G(b,sb)-G(b,sb)).abs().max(); need(float(light_same)<1e-6,'non-deterministic dry output')
    for it in range(1,nstep+1):
        x,r=draw(it,bs); x=ordered(x); r=ordered(r); st=summary(bands(r)).detach(); sx=summary(bands(x)).detach(); alpha=.4+.6*torch.rand((bs,1,1,1),device='cuda'); alpha=torch.where(torch.rand_like(alpha)<.12,0.,alpha); damaged=corrupt(r,sx,alpha)
        for o in (og,od): o.param_groups[0]['lr']=.0002*min(1.,max(.05,2*(1-it/nstep))) if not probe else (.0002 if it<4 else 0.)
        source_target_style=style_for(sx,bank); fake,rec=G(torch.cat((x,damaged)),torch.cat((source_target_style,st))).chunk(2,0); fp=local_windows(fake); rp=local_windows(r)
        dloss=F.relu(1-dg(r)).mean()+F.relu(1+dg(fake.detach())).mean()+F.relu(1-dl(rp)).mean()+F.relu(1+dl(fp.detach())).mean()
        od.zero_grad(set_to_none=True); dloss.backward(); torch.nn.utils.clip_grad_norm_(D.parameters(),10.,error_if_nonfinite=True); od.step()
        D.requires_grad_(False); adv=-.5*(dg(fake).mean()+dl(fp).mean()); mr,_,br,hr=bands(r); _,_,bc,hc=bands(rec,mr)
        pair=(rec-r).abs().mean(); fine=(bc-br).abs().mean()+(hc-hr).abs().mean(); sign=local_sign_penalty(x,fake); style=((summary(bands(fake))-source_target_style).abs()*G.scale).mean()
        gloss=.35*adv+13*pair+12*fine+3.0*sign+1.3*style
        og.zero_grad(set_to_none=True); gloss.backward(); torch.nn.utils.clip_grad_norm_(G.parameters(),10.,error_if_nonfinite=True); og.step(); D.requires_grad_(True)
        with torch.no_grad():
            rate=0. if it<=60 or probe else .995
            for pe,pg in zip(ema.parameters(),G.parameters(),strict=True): pe.lerp_(pg,1-rate)
        if it==1:
            first_change=[float((v.detach().cpu()-init).abs().max()) for v,init in ((G.head.weight,hot0),(dl.net[0].weight_orig,d0),(dg.net[0].weight_orig,dg0))]; need(min(first_change)>0,'no real generator or discriminator update'); write_new(d/'first_step.json',{'batch':bs,'weight_change':first_change,'paired_input_difference_gray':drift,'first_source_no_rejected':True})
        if probe and it==3: z3=[v.detach().cpu().clone() for v in (G.head.weight,dl.net[0].weight_orig,dg.net[0].weight_orig)]
        if probe or it==1 or it%150==0 or it==nstep:
            torch.cuda.synchronize(); reading=gpu_check(); samples.append(reading); need(reading['shared_bytes']-m0['shared_bytes']<=256*2**20,'shared memory grew too far')
            vals=[float(t.detach()) for t in (gloss,dloss,pair,fine,sign,style)]; need(all(math.isfinite(v) for v in vals),'nonfinite training readout')
            print(json.dumps({'step':it,'g':round(vals[0],5),'d':round(vals[1],5),'paired_mae':round(vals[2],5),'local_sign':round(vals[4],5),'seconds':round(time.monotonic()-start,2),'gpu_shared_mib':round(reading['shared_bytes']/2**20,2)}),flush=True)
    common={'pass':True,'batch':bs,'steps':nstep,'generator_parameters':sum(p.numel() for p in G.parameters()),'weight_change_first':first_change,'alloc_peak':torch.cuda.max_memory_allocated(),'dedicated_sampled_max':max(v['dedicated_bytes'] for v in samples),'shared_sampled_max':max(v['shared_bytes'] for v in samples),'paired_input_difference_gray':drift}
    if probe:
        need(all(torch.equal(v.detach().cpu(),w) for v,w in zip((G.head.weight,dl.net[0].weight_orig,dg.net[0].weight_orig),z3,strict=True)),'zero-rate control failed'); write_new(d/'checked.json',common); return
    with torch.inference_mode():
        vx=to_img(V); pred=ema(vx,style_for(summary(bands(vx)),bank)); new=(pred[:,0]*255).round().to(torch.uint8); need(torch.equal(new[V<=8],V[V<=8]),'preview black guard')
        low=bank[2][2,1]; high=bank[2][13,2]; condition_difference=float((ema(vx,low.expand(len(vx),4))-ema(vx,high.expand(len(vx),4))).abs().mean()*255)
        err=[]
        for t,orig in enumerate(rh[hs].split(16)):
            truth=to_img(orig.cuda()); target=summary(bands(truth)); which=eval_styles[t*16:t*16+len(truth)]; style_src=sc[torch.as_tensor(which,device=sc.device)]; pert=corrupt(truth,style_src,.85); rec=ema(pert,target); preview_rule=ema(pert,style_for(summary(bands(pert)),bank)); trivial=corrupt(pert,target,1.)
            mae=lambda v:(v-truth).abs().mean((1,2,3)).cpu().tolist(); err.extend(zip(mae(pert),mae(rec),mae(preview_rule),mae(trivial),strict=True))
    ea=np.asarray(err)*255; common['holdout_metrics_columns']=['corrupted','paired_true_style','actual_preview_rule','simple_true_style_rescale']; common['holdout_mae_by_source_style']={name:ea[eval_styles//512==j].mean(0).tolist() for j,name in enumerate(('synthetic_hot','synthetic_normal','official_hot','official_normal'))}; common['holdout_mae_all']=ea.mean(0).tolist(); common['condition_map_sha256']=digest((d/'condition_map.json').read_bytes())
    torch.save(ema.state_dict(),d/'renderer_ema.pt'); np.savez_compressed(d/'review.npz',before=V.cpu().numpy(),after=new.cpu().numpy(),ids=np.array(REVIEW_IDS),families=np.array(EXPECTED_TYPES)); common.update(condition_difference_gray=condition_difference,holdout_real_n=len(err),holdout_corrupt_mae_gray=float(np.mean(err,0)[0]*255),holdout_restored_mae_gray=float(np.mean(err,0)[1]*255),preview_pixel_sha256=[digest(v.tobytes()) for v in new.cpu().numpy()]); write_new(d/'metrics.json',common)
    write_new(d/'DONE.json',{k:digest((d/k).read_bytes()) for k in ('renderer_ema.pt','review.npz','inputs.json','first_step.json','metrics.json','condition_map.json','style_bank.npz')})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); m=p.add_mutually_exclusive_group(required=True); m.add_argument('--probe',action='store_true'); m.add_argument('--train',action='store_true'); p.add_argument('--batch',type=int,required=True); a=p.parse_args(); run(a.probe,a.batch)
