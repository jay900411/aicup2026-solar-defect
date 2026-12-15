"""標記先行的產圖實驗。只有產圖器與其判別器，不是比賽熱點分類器。"""
import argparse,copy,csv,hashlib,json,math,os,random,shutil,sys,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lcond_inputs import AREA,ROOT,LEDGER,Images,Sampler,packed_set,target_images,requests,freeze_requests,rowlabel,sha,enc,read,newfile,need
from lcond_labels import verify
from lcond_models import LabelGenerator,Judges,TYPES,PARENT,UNLABELLED,tags,semantic_losses
from local_pair_renderer import to_img,bands,summary,corrupt,fit_styles,style_for,local_windows,local_sign_penalty
from fold_refiner_gpu_probe import card,process_memory

SEED=72431; STEPS=4096; BS=8

def stamp(model):
    h=hashlib.sha256()
    for k,w in sorted(model.state_dict().items()): h.update(k.encode());h.update(w.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def gpu_measure(initial=None):
    m=process_memory(); need(m['shared_bytes']<=512*2**20 and (initial is None or m['shared_bytes']-initial<=256*2**20) and card()['free_mib']>=1024,'shared GPU safety stop');return m

def auc(pos,neg):
    a=np.asarray(pos);b=np.sort(neg);return float(((np.searchsorted(b,a,'left')+np.searchsorted(b,a,'right'))*.5).mean()/len(b)) if len(a) and len(b) else None

def aug(x):
    # 不翻轉側向、不補畫圖樣；兩種判別器讀法看到同一份輕度灰階擾動。
    g=torch.rand(len(x),1,1,1,device=x.device)*.12+.94;o=(torch.rand_like(g)-.5)*.035;return torch.where(x>8/255,(x*g+o).clamp(0,1),x)

@torch.inference_mode()
def judge_test(d,rr,a):
    y=np.array([r['label']=='hotspot' for r in rr]); official=np.array([r['source']=='official' for r in rr]); fl=np.array([r['group'] for r in rr]);types=np.array([tags(r['label'],r['subtype'])[1] for r in rr]); res={}
    d.eval()
    for view in ('native','s61'):
        pred=[[],[],[]]
        for u in a[view].split(32):
            vals=d.semantic(to_img(u.cuda()))
            for v,k in zip(vals[:3],pred,strict=True):k.append(v.float().cpu().numpy())
        g,c,f=map(np.concatenate,pred); gm=g[:,1]-g[:,0];cm=c[:,1]-c[:,0]; m={}
        for group in ['all']+sorted(set(fl[official])):
            ok=official if group=='all' else official&(fl==group);hot=ok&y;neg=ok&~y
            if not ok.any():continue
            tracks={r['track'] for r,v in zip(rr,hot,strict=True) if v and r['track'] is not None}
            # 亮正常以來源數值在各航次的相對 80 百分位選，不用任一個判別器挑。
            hard=np.zeros(len(rr),bool)
            for fg in set(fl[neg]):
                idx=np.flatnonzero(neg&(fl==fg));p=np.array([rr[i]['rel_p95'] for i in idx]);hard[idx[p>=np.quantile(p,.8)]]=True
            def stats(v):return {'auc':auc(v[hot],v[neg]),'auc_vs_bright_normal':auc(v[hot],v[hard]),'hot_right':int(np.sum(v[hot]>0)),'normal_right':int(np.sum(v[neg]<0)),'ties':int(np.sum(v[ok]==0)),'bright_normal_fp':int(np.sum(v[hard]>0))}
            m[group]={'n_hot':int(hot.sum()),'n_normal':int(neg.sum()),'n_bright_normal':int(hard.sum()),'estimated_hot_tracks':len(tracks),'whole_only':stats(gm),'whole_and_local':stats(cm)}
        known=np.flatnonzero((~official)&(types>0)); fs={};par=np.array(PARENT)
        for t in sorted(set(types[known].tolist())):
            ix=known[types[known]==t]; siblings=np.flatnonzero(par==PARENT[t]); top=siblings[f[ix][:,siblings].argmax(1)]; wrong=siblings[siblings!=t]; fs[TYPES[t]]={'n':len(ix),'within_parent_correct':int((top==t).sum()),'mean_true_minus_strongest_wrong':float(np.mean(f[ix,t]-f[ix][:,wrong].max(1)))}
        res[view]={'official':m,'synthetic_type_known':fs}
    return res

def draw_tensors(a,idx,nat):
    ix=torch.as_tensor(idx,device=a['s61'].device); use=torch.as_tensor(nat,device=ix.device);uint=torch.where(use[:,None,None],a['native'][ix],a['s61'][ix]);return to_img(uint),a['y'][ix],a['t'][ix],to_img(a['roi'][ix]),a['valid'][ix],ix

def write_labels(d,rows,plan,images):
    need(len(plan)==len(images),'generation count mismatch');by={r['id']:r for r in rows};out=[]
    for req,pixels in zip(plan,images,strict=True):
        source=by[req['prelabel']['id']];need(req['seq']==len(out) and req['prelabel']==rowlabel(source) and req['label_hash']==sha(enc(rowlabel(source))),'refuse to relabel generated output')
        out.append(dict(req,image_file='images.npy',image_index=req['seq'],image_sha256=sha(pixels.tobytes()),human_approved=False,downstream_released=False))
    np.save(d/'images.npy',images,allow_pickle=False);newfile(d/'image_labels.jsonl',b''.join(enc(q)+b'\n' for q in out));chk=np.load(d/'images.npy',mmap_mode='r',allow_pickle=False);disk=[json.loads(l) for l in (d/'image_labels.jsonl').read_bytes().splitlines()]
    need(len(chk)==len(plan)==len(disk) and all(z['image_index']==i and z['prelabel']==r['prelabel'] and z['image_sha256']==sha(chk[i].tobytes()) and not z['downstream_released'] for i,(r,z) in enumerate(zip(plan,disk,strict=True))),'stored image/label pair changed');return out

def run(mode,b,arm):
    need((mode=='probe' and b in (1,BS)) or (mode=='train' and b==BS and arm in ('control','feedback')),'unexpected protocol');area=AREA/(f'probe_b{b}' if mode=='probe' else arm);need(not area.exists(),'output exists'); free=card()['free_mib']; threshold=4096
    if mode=='train' or b>1:
        p=read(AREA/('probe_b8' if mode=='train' else 'probe_b1')/'PASS.json');need(p['status']=='passed','missing smaller probe');threshold=max(5000,2048+2*math.ceil(p['dedicated_max']/2**20))
    need(free>=threshold and shutil.disk_usage(ROOT).free>=3*2**30,'insufficient GPU or disk space'); labels,receipt=verify(ROOT);plan,frozen=requests(labels);bank=Images();rr,a=packed_set(labels,bank,'train','cuda');sampler=Sampler(rr);rt,rh=target_images();rt=rt.cuda(); area.mkdir(parents=True,exist_ok=False)
    train_keys=sha(enc([r['id'] for r in rr]));need(all(r['split']=='train' and r['group']!='G04' for r in rr),'not strictly fit data'); seed=SEED;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);rng=np.random.default_rng(seed);calrng=np.random.default_rng(seed+1)
    G=LabelGenerator().cuda();ema=copy.deepcopy(G).eval().requires_grad_(False);D=Judges().cuda(); optG=torch.optim.Adam(G.parameters(),lr=.0002,betas=(.5,.999));optD=torch.optim.Adam(D.parameters(),lr=.0002,betas=(.5,.999));initial={'G':stamp(G),'D':stamp(D)}; wp=lambda:[z.detach().cpu().clone() for z in (G.head.weight,G.label_film[-1].weight,D.board.net[0].weight_orig,D.patch.net[0].weight_orig,D.semantic.coarse.weight,D.semantic.fine.weight)]
    original_wp=wp(); seen=Counter(); schedule=hashlib.sha256(); first=gpu_measure(); mem=[first];torch.cuda.reset_peak_memory_stats(); nd=4 if mode=='probe' else STEPS
    with torch.no_grad():
        ci,cn,_=sampler.draw(calrng,0,2048); sx=torch.cat([summary(bands(draw_tensors(a,i,n)[0])) for i,n in zip(np.array_split(ci,64),np.array_split(cn,64),strict=True)]);rs=torch.cat([summary(bands(to_img(u))) for u in rt.split(32)]);styles=fit_styles(sx,rs);np.savez(area/'styles.npz',cuts=styles[0].cpu().numpy(),detail=styles[1].cpu().numpy(),table=styles[2].cpu().numpy());need(torch.equal(style_for(sx[:8],styles),torch.cat([style_for(v[None],styles) for v in sx[:8]])),'batch-dependent style mapping')
    newfile(area/'run_inputs.json',enc({'ledger_sha256':frozen['ledger_sha256'],'requests_sha256':frozen['requests_sha256'],'fit_ids_sha256':train_keys,'n_fit':len(rr),'initial':initial,'style_table_sha':sha(styles[2].cpu().numpy().tobytes()),'targets':{'train':len(rt),'hold':len(rh)},'frozen_roi':frozen['roi_sha256'],'rejected_generated_sources':0,'G04_used':False})); t0=time.monotonic();grad_evidence=None
    for it in range(1,nd+1):
        idx,native,slots=sampler.draw(rng,it,b);x,y,t,m,v,ix=draw_tensors(a,idx,native);ti=rng.integers(len(rt),size=b);real=to_img(rt[torch.as_tensor(ti,device='cuda')]); refstyle=summary(bands(real)); sx=summary(bands(x)); targetstyle=style_for(sx,styles);alpha=torch.as_tensor(rng.uniform(.4,1,(b,1,1,1)).astype('float32'),device='cuda'); damaged=corrupt(real,sx,alpha);valid=v&torch.as_tensor(rng.random(b)>.20,device='cuda');yy=torch.full_like(y,UNLABELLED);tt=torch.zeros_like(t)
        schedule.update(enc([idx.tolist(),native.tolist(),ti.tolist(),valid.tolist()])); seen.update((rr[i]['source'],rr[i]['label'],rr[i]['subtype'],'native' if n else 's61') for i,n in zip(idx,native,strict=True));
        if it==1:
            for j,i in enumerate(idx):need(sha((255*x[j,0]).round().byte().cpu().numpy().tobytes())==rr[i][('native' if native[j] else 's61')+'_sha256'] and tags(rr[i]['label'],rr[i]['subtype'])==(int(y[j]),int(t[j])),'actual model input and original label disagree')
        for op in (optG,optD):op.param_groups[0]['lr']=.0002*(min(1.,max(.05,2*(1-it/nd))) if mode=='train' else float(it<4))
        fake,rec=G(torch.cat((x,damaged)),torch.cat((targetstyle,refstyle)),torch.cat((y,yy)),torch.cat((t,tt)),torch.cat((m,torch.zeros_like(m))),torch.cat((valid,torch.zeros_like(v)))).chunk(2,0)
        fp=local_windows(fake);rp=local_windows(real);pick=np.flatnonzero(slots>=2); add_idx=ix[pick]; ax=torch.cat((x,torch.where(torch.as_tensor(native[pick],device='cuda')[:,None,None,None],to_img(a['s61'][add_idx]),to_img(a['native'][add_idx]))));ay=torch.cat((y,y[pick]));at=torch.cat((t,t[pick]));am=torch.cat((m,m[pick]));av=torch.cat((v,v[pick]));
        gs,cs,fs,ls=semantic_losses(D.semantic(aug(ax)),ay,at,am,av);auth=F.relu(1-D.board(real)).mean()+F.relu(1+D.board(fake.detach())).mean()+F.relu(1-D.patch(rp)).mean()+F.relu(1+D.patch(fp.detach())).mean();dloss=auth+.45*gs+cs+.8*fs+.25*ls
        optD.zero_grad(set_to_none=True);dloss.backward();torch.nn.utils.clip_grad_norm_(D.parameters(),10.,error_if_nonfinite=True);optD.step();D.requires_grad_(False);D.eval()
        adv=-.5*(D.board(fake).mean()+D.patch(fp).mean());_,cl,ft,loc=semantic_losses(D.semantic(fake),y,t,m,v); sem=cl+.7*ft+.15*loc
        lam=(.60 if arm=='feedback' or mode=='probe' else 0.)*(1. if mode=='probe' else min(1.,max(0.,(it-256)/768.)))
        if it==(1 if mode=='probe' else 257):
            gg=torch.autograd.grad(sem,fake,retain_graph=True)[0];gsize=float(gg.abs().sum());need(math.isfinite(gsize) and gsize>0,'no semantic guidance to pixels');grad_evidence={'step':it,'semantic_pixel_gradient_abs_sum':gsize,'applied_weight':lam};newfile(area/'semantic_gradient.json',enc(grad_evidence))
        mr,_,br,hr=bands(real);_,_,bc,hc=bands(rec,mr); gl=.65*adv+11*(rec-real).abs().mean()+9*((bc-br).abs().mean()+(hc-hr).abs().mean())+2.5*local_sign_penalty(x,fake)+1.1*((summary(bands(fake))-targetstyle).abs()*G.scale).mean()+lam*sem
        optG.zero_grad(set_to_none=True);gl.backward();torch.nn.utils.clip_grad_norm_(G.parameters(),10.,error_if_nonfinite=True);optG.step();D.requires_grad_(True);D.train()
        with torch.no_grad():
            rate=0. if mode=='probe' or it<=64 else .995
            for a0,b0 in zip(ema.parameters(),G.parameters(),strict=True):a0.lerp_(b0,1.-rate)
        if it==1:
            changes=[float((z-w).abs().max()) for z,w in zip(wp(),original_wp,strict=True)];need(min(changes[:5])>0 and (b==1 or changes[-1]>0),'missing true parameter update');newfile(area/'first.json',enc({'weight_delta':changes,'source_ids':[rr[i]['id'] for i in idx],'source_tags':list(zip(y.tolist(),t.tolist())),'native':native.tolist(),'included_sources':[rr[i]['source'] for i in idx]}))
        if mode=='probe' and it==3:z3=wp()
        if mode=='probe' or it in (1,257,nd) or it%150==0:
            mem.append(gpu_measure(first['shared_bytes']));vv=[float(z.detach()) for z in (gl,dloss,auth,cs,fs)];need(all(map(math.isfinite,vv)),'nonfinite objective');print(json.dumps({'step':it,'arm':arm,'g':round(vv[0],3),'d':round(vv[1],3),'semantic_coarse':round(vv[3],3),'type':round(vv[4],3),'semantic_weight':round(lam,4),'seconds':round(time.monotonic()-t0,1),'shared_mib':mem[-1]['shared_bytes']/2**20}),flush=True)
    met={'arm':arm,'batch':b,'steps':nd,'initial':initial,'train_ids':train_keys,'schedule_sha256':schedule.hexdigest(),'dedicated_max':max(x['dedicated_bytes'] for x in mem),'shared_max':max(x['shared_bytes'] for x in mem),'allocated_peak':torch.cuda.max_memory_allocated(),'G_params':sum(p.numel() for p in G.parameters()),'D_params':sum(p.numel() for p in D.parameters()),'seen':{'/'.join(k):v for k,v in seen.items()},'semantic_gradient':grad_evidence,'label_ledger':frozen['ledger_sha256'],'generation_requests':frozen['requests_sha256']}
    if mode=='probe':
        need(all(torch.equal(z,x) for z,x in zip(wp(),z3,strict=True)),'nonzero parameter change at zero LR');newfile(area/'PASS.json',enc(met|{'status':'passed'}));return
    rd,av=packed_set(labels,bank,'dev','cpu'); judge=judge_test(D,rd,av);newfile(area/'critic_dev.json',enc(judge));allim=[];by={r['id']:r for r in labels}
    with torch.inference_mode():
        for k in range(0,len(plan),8):
            sub=plan[k:k+8];rs=[by[q['prelabel']['id']] for q in sub]; xx=to_img(torch.from_numpy(np.stack([bank.pixels(r,q['source_view']) for r,q in zip(rs,sub,strict=True)])).cuda()); roi=to_img(torch.from_numpy(np.stack([bank.roi(r)[0] for r in rs])).cuda());valid=torch.tensor([bank.roi(r)[1] for r in rs],device='cuda');yv,tv=map(list,zip(*[tags(r['label'],r['subtype']) for r in rs]));y=torch.tensor(yv,device='cuda');t=torch.tensor(tv,device='cuda');st=style_for(summary(bands(xx)),styles);image=ema(xx,st,y,t,roi,valid);u=(image[:,0]*255).round().byte();orig=(xx[:,0]*255).round().byte();need(torch.equal(u[orig<=8],orig[orig<=8]),'black guard failed');allim.append(u.cpu().numpy())
            if k==0:
                neutral=ema(xx,st,torch.full_like(y,UNLABELLED),torch.zeros_like(t),roi,valid);other=ema(xx,st,1-y,torch.zeros_like(t),roi,valid);alt=t.clone()
                for j,n in enumerate(tv):
                    sib=[i for i,h in enumerate(PARENT) if h==yv[j] and i!=n];alt[j]=sib[0]
                other_type=ema(xx,st,y,alt,roi,valid);met['fixed_input_condition_change_gray']={'neutral':float((image-neutral).abs().mean()*255),'coarse_and_unknown_subtype':float((image-other).abs().mean()*255),'same_coarse_different_type':float((image-other_type).abs().mean()*255)}
    pairs=write_labels(area,labels,plan,np.concatenate(allim));met.update(pair_count=len(pairs),review_count=sum(p['role']!='staged_train' for p in pairs),staged_train_count=sum(p['role']=='staged_train' for p in pairs),elapsed_s=round(time.monotonic()-t0,2));torch.save(ema.state_dict(),area/'generator.pt');torch.save(D.state_dict(),area/'judges.pt');newfile(area/'metrics.json',enc(met)); files=('generator.pt','judges.pt','styles.npz','run_inputs.json','first.json','semantic_gradient.json','metrics.json','critic_dev.json','image_labels.jsonl','images.npy');newfile(area/'DONE.json',enc({n:sha((area/n).read_bytes()) for n in files}))

if __name__=='__main__':
    ap=argparse.ArgumentParser();a=ap.add_mutually_exclusive_group(required=True);a.add_argument('--freeze',action='store_true');a.add_argument('--probe',action='store_true');a.add_argument('--train',action='store_true');ap.add_argument('--arm',choices=('feedback','control'),default='feedback');ap.add_argument('--batch',type=int,default=BS);z=ap.parse_args()
    if z.freeze:print(json.dumps(freeze_requests(verify(ROOT)[0])),flush=True)
    else:run('probe' if z.probe else 'train',z.batch,z.arm)
