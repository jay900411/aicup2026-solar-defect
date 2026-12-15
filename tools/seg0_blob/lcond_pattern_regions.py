"""回播原本的亮格、亮條、干擾及大片亮區中的斷續黑框。位置是附加提示，不改圖片、不猜測試標記。"""
import argparse,base64,csv,hashlib,json,random,sys
from pathlib import Path
PRIMITIVES = None  # 封裝錨點
HASH='83cbee7e2e6fd8498e51a907f095f0afd2fb3f1224670296f9d0cd7968ab8b7a'
def sha(b):return hashlib.sha256(b).hexdigest()
def need(x,m):
    if not x:raise ValueError(m)
def pack(out):
    me=Path(__file__).resolve(); b=(me.parents[1]/'v33a_chain/synth_2b_remote.py').read_bytes();need(sha(b)==HASH,'unknown original simulator');src=me.read_text(encoding='utf-8');mark='PRIMITIVES = None  # 封裝錨點\n';need(src.count(mark)==1,'bundle seam')
    with out.open('x',encoding='utf-8') as f:f.write(src.replace(mark,'PRIMITIVES = '+repr(base64.b64encode(b).decode())+'\n'))
def run():
    import numpy as np,cv2
    cv2.setNumThreads(1);r=Path(sys.executable).parents[2];a=r/'runs/synth_keep/aicup_synth'; dest=r/'runs/research_20261202/lcond_2b_roi_v1.npz';need(not dest.exists(),'existing mask archive')
    raw=base64.b64decode(PRIMITIVES,validate=True);need(sha(raw)==HASH,'wrong simulator'); head=raw.decode('utf-8').split('# 基本合成（')[0];head=head[:head.index('t0 = time.time()')]+head[head.index('tr = ROOT/'): ] if 'tr = ROOT/' in head else head[:head.index('t0 = time.time()')]+head[head.index("tr = ROOT / 'data/train"):]
    old='return np.clip(img + rng.uniform(15, 60) * pat, 0, 255)';need(head.count(old)==1,'basic seam');head=head.replace(old,old+', pat'); old='return np.clip(img + pat, 0, 255), dark';need(head.count(old)==1,'region seam');head=head.replace(old,old+', cv2.warpPerspective(np.maximum(sq,ring) if inner else reg, M, (W,H), flags=cv2.INTER_LINEAR)*mask'); ns={};exec(compile(head,'original_roi_primitives','exec'),ns)
    files={n:(list(csv.DictReader((a/n/'manifest_IR.csv').open(encoding='utf-8-sig',newline=''))),np.load(a/n/'crops_IR.npy',mmap_mode='r',allow_pickle=False)) for n in ('merged2f_s61','merged2bii_s61')};result={};gt=ns['gt']; frames=ns['frames']
    for which,seed,name,nneed in [('base',20261126,'merged2f_s61',4),('extra',20261127,'merged2bii_s61',2)]:
        rows,arr=files[name];start=53402 if which=='base' else len(rows)-3000; off=start; ids=[]; masks=[];rng=random.Random(seed);order=frames[:];rng.shuffle(order)
        for fi in range(1500):
            k=order[fi%len(order)]; objs=gt[k];cand=ns['cands'](objs,nneed)
            if cand is None:continue
            picks=rng.sample(cand,nneed);g=cv2.imread(str(ns['tr']/'IR/image'/Path(k).name),cv2.IMREAD_GRAYSCALE).astype(np.float32); pats=[]
            if which=='base':
                types=ns['TYPES'][:];rng.shuffle(types)
                for j,kind in zip(picks,types,strict=True): g,pat=ns['add_pattern'](g,ns['box'](objs[j]),kind,rng);pats.append(pat)
            else:
                rp=ns['region_params'](rng);types=['neg_region','pos_region_cell']
                for n,j in enumerate(picks):
                    g,dk,pat=ns['add_region'](g,ns['box'](objs[j]),rp,bool(n),rng);pats.append(pat)
                    if n and dk:types[n]='pos_region_cell_dark'
            qs,sx,sy,rendered=ns['render'](g.astype(np.uint8),objs); H,W=rendered.shape
            for j,kind,pat in zip(picks,types,pats,strict=True):
                row=rows[off];need(row['key']==f'synth/{Path(k).stem}/{j}/{kind}' and int(row['idx'])==off,'source key mismatch');q=qs[j]*np.array([sx,sy],np.float32);tile=ns['warp_module'](rendered,q,80,128);need(np.array_equal(tile,arr[off,0]),'not the originally used image: '+str(off)); p=cv2.resize(pat.astype(np.float32),(W,H),interpolation=cv2.INTER_AREA) if pat.shape!=(H,W) else pat
                m=np.clip(np.rint(255*ns['warp_module'](p,q,80,128)),0,255).astype('uint8');ids.append(off);masks.append(m);off+=1
        need(len(ids)==(5412 if which=='base' else 3000),'incomplete source family replay');result[which+'_ids']=np.array(ids);result[which+'_roi']=np.stack(masks)
    np.savez_compressed(dest,**result);print(json.dumps({'sha256':sha(dest.read_bytes()),'base':len(result['base_ids']),'extra':len(result['extra_ids']),'zero_masks':{k:int((v.reshape(len(v),-1).max(1)==0).sum()) for k,v in result.items() if k.endswith('_roi')}}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--pack',type=Path);g.add_argument('--run',action='store_true');a=p.parse_args();pack(a.pack) if a.pack else run()
