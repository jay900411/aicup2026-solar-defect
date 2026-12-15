"""新產圖完成後：重開已存 EMA 與條件表，核對同八張原始來源的成品，並做目標近鄰檢查。
唯讀模型與照片；不做訓練。資料主機以 python -I -B - --release <release tag> 經 stdin 執行。
"""
import argparse,csv,hashlib,json,os,re,sys
from pathlib import Path
import numpy as np

def need(x,msg):
    if not x:raise ValueError(msg)

def run(tag):
    import torch
    r=Path(sys.executable).parents[2]; root=r/'code_releases'/tag; area=r/'runs/research_20261202/local_pair_R1b'; cand=area/'candidate'; read=lambda p:json.loads(p.read_bytes()); sha=lambda b:hashlib.sha256(b).hexdigest()
    need(re.fullmatch(r'localpair-[0-9a-f]{12}',tag) and tag=='localpair-'+sha((root/'bundle.json').read_bytes())[:12],'unverified release'); hashes=read(root/'bundle.json');need(all(sha((root/k).read_bytes())==v for k,v in hashes.items()),'release changed')
    need(read(area/'state.json')['status']=='verified','training not verified'); outputs=read(cand/'DONE.json');need(all(sha((cand/k).read_bytes())==v for k,v in outputs.items()),'result changed');m=read(cand/'metrics.json'); c=read(cand/'condition_map.json')
    sys.path.insert(0,str(root)); import local_pair_renderer as module
    torch.set_num_threads(2); device='cpu' # 不為驗收另佔共用顯卡；CPU/CUDA 浮點捨入差須量出來。
    model=module.Generator().to(device).eval(); weights=torch.load(cand/'renderer_ema.pt',map_location=device,weights_only=True); model.load_state_dict(weights,strict=True);need(all(torch.isfinite(v).all().item() for v in weights.values()),'nonfinite saved weight')
    with np.load(cand/'review.npz',allow_pickle=False) as f:x=f['before']; y=f['after']; need(f['ids'].tolist()==list(module.REVIEW_IDS),'wrong review rows')
    with np.load(cand/'style_bank.npz',allow_pickle=False) as f:
        need(sha(f['table'].tobytes())==c['style_witness_sha256'] and c['heldout_styles_per_group']==[128]*4,'bad style bank'); bank=tuple(torch.from_numpy(f[k]) for k in ('cuts','detail','table'))
    with torch.inference_mode():
        v=module.to_img(torch.from_numpy(x)); sty=module.style_for(module.summary(module.bands(v)),bank); z=(model(v,sty)[:,0]*255).round().byte().numpy()
    diff=np.abs(z.astype('int16')-y.astype('int16')); need(np.array_equal(z[x<=8],x[x<=8]),'black guard failed'); need(diff.max()<=1 and np.mean(diff>0)<.005,'CPU replay not equivalent at 8-bit precision; inspect before delivery')
    t=r/'runs/submit/v5c/crops_ir'; seg=set(read(r/'code_releases/fold208-7c0986985dac/seg0_frames.json')); rows=list(csv.DictReader((t/'manifest_IR.csv').open(encoding='utf-8-sig',newline=''))); frs=sorted(seg); hold=set(np.random.default_rng(12345).choice(frs,len(frs)//5,replace=False).tolist()); ar=np.load(t/'crops_IR.npy',mmap_mode='r',allow_pickle=False)
    idx=lambda pool:[int(w['idx']) for w in rows if Path(w['key']).stem in pool]; real=np.ascontiguousarray(ar[idx(seg-hold),0]); ref=np.ascontiguousarray(ar[idx(hold),0]); wit=read(r/'runs/research_20261202/local_target_pixels_v1.json'); need(sha(memoryview(real))==wit['pixels_sha256']['train'] and sha(memoryview(ref))==wit['pixels_sha256']['hold'],'target witness mismatch')
    seen={sha(v.tobytes()) for v in real}; exact=sum(sha(v.tobytes()) in seen for v in y)
    def small(a):return a.reshape(-1,16,8,10,8).mean((2,4)).astype(np.float32).reshape(-1,160)
    def centered(a):
        v=a-a.mean(1,keepdims=True); return v/np.maximum(v.std(1,keepdims=True),2.)
    def nearest(a,b):
        dist=(a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T; return np.argpartition(dist,15,axis=1)[:,:16]
    q=np.concatenate((y,ref[np.random.default_rng(70412).choice(len(ref),128,replace=False)])); u,v=small(q),small(real); p1,p2=nearest(u,v),nearest(centered(u),centered(v)); near=[]
    for a,i,j in zip(q,p1,p2,strict=True): near.append(float(np.abs(real[np.unique(np.r_[i,j])].astype('int16')-a.astype('int16')).mean((1,2)).min()))
    lo=float(np.percentile(near[8:],5)); rep={'weight_sha256':outputs['renderer_ema.pt'],'review_sha256':outputs['review.npz'],'probe_target_pixels_sha256':wit['pixels_sha256'],'source_groups':read(cand/'inputs.json')['groups_n'],'condition_difference_gray':m['condition_difference_gray'],'holdout_metrics_columns':m['holdout_metrics_columns'],'holdout_mae_all':m['holdout_mae_all'],'holdout_mae_by_source_style':m['holdout_mae_by_source_style'],'cpu_vs_saved_max':int(diff.max()),'cpu_vs_saved_changed_pixels':int((diff!=0).sum()),'exact_train_targets_among_eight':exact,'shortlist_min_mae_per_preview':near[:8],'holdout_128_shortlist_mae_p5':lo,'num_preview_below_ref_p5':sum(v<lo for v in near[:8])}
    need(exact==0,'exact target duplicate in the displayed outputs'); print(json.dumps(rep),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--release',required=True);run(p.parse_args().release)
