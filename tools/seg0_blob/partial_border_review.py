"""回溯部分黑邊，不訓練、不改標籤。--pack 在本機把已保存的來源模擬器（只使用其讀取及函式定義段）嵌入唯讀診斷。
資料主機 --run：回播成員與亂數，精確重建展示與對照樣本；--pack/--unpack 不需第三方套件。
"""
import argparse,base64,csv,hashlib,io,json,os,random,sys
from collections import Counter
from pathlib import Path
SOURCE = None  # 封裝時寫入
SRC_HASH='299eb4635158627cc9469d9bc318d218bccae95c7ba674ac0dafbffbd8b5a339'

def sha(b):return hashlib.sha256(b).hexdigest()
def check(x,m):
    if not x:raise ValueError(m)
def load(p):return json.loads(p.read_bytes())

def pack(p):
    me=Path(__file__); b=(me.resolve().parents[1]/'v33a_chain/synth_2f_remote.py').read_bytes();check(sha(b)==SRC_HASH,'source version changed')
    s=me.read_text(encoding='utf-8');mark='SOURCE = None  # 封裝時寫入\n';check(s.count(mark)==1,'ambiguous pack')
    with p.open('x',encoding='utf-8') as f:f.write(s.replace(mark,'SOURCE = '+repr(base64.b64encode(b).decode('ascii'))+'\n'))

def run(save_labels=False,save_regions=False):
    import cv2,numpy as np,torch
    from PIL import Image,ImageDraw,ImageFont
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(2);cv2.setNumThreads(1); r=Path(sys.executable).parents[2]; root=r/'runs/synth_keep/aicup_synth'; store=r/'runs/research_20261202'; d=root/'merged2f_s61'; newdir=store/'local_pair_R1b/candidate'; olddir=root/'gan2f_source_folds/G04/g1'; sel=[] if save_labels else load(store/'g04_refit_7c0986985dac/review_v1/selection.json')['source_tiles']
    b=base64.b64decode(SOURCE,validate=True);check(sha(b)==SRC_HASH,'bad renderer anchor'); src=b.decode('utf-8').split('import tempfile, time')[0]; mark="return {'sq': g(blob),";check(src.count(mark)==1,'unknown shape return')
    src=src.replace(mark,"return {'sides': tuple(sides) if kind=='V2' else (), 'bounds': (x0,y0,x1,y1), 'sq': g(blob),"); ns={};exec(compile(src,'pinned_original_primitives','exec'),ns)
    rows=list(csv.DictReader((d/'manifest_IR.csv').open(encoding='utf-8-sig',newline=''))); ar=np.load(d/'crops_IR.npy',mmap_mode='r',allow_pickle=False); n0=len(rows)-3000
    check(len(rows)==61814 and all(int(row['idx'])==i for i,row in enumerate(rows)) and all(w['key'].endswith(('/pos_V1','/pos_V2','/neg_V1','/neg_V2')) for w in rows[n0:]),'unexpected source order')
    old_idx=load(store/'paired_source_folds_G01_G02_G03_G04_v1.json')['folds']['G04']['train_idx']; blocked={rows[v['source_index']]['key'].split('/')[1] for v in sel}; deframe=lambda w:w['key'].split('/')[1] if w['group']=='EXT' else w['frame']; eligible={i for i in old_idx if deframe(rows[i]) not in blocked}; pool=Counter(rows[i]['key'].split('/')[-1] for i in eligible if rows[i]['label']=='hotspot' and rows[i]['group']=='EXT')
    # 只記錄原來源程式可抽到的框，不使用新舊成品挑例。
    frames=ns['frames'][:]; rng=random.Random(20261202);rng.shuffle(frames);gt=ns['gt']; geo={}; stats=Counter(); estats=Counter(); infos={}; margins={}; fi=0
    for n in range(1500):
        while True:
            k=frames[fi%len(frames)];fi+=1; objs=gt[k]
            if k not in geo: geo[k]=(ns['cands'](objs,2),[ns['box'](o) for o in objs])
            cand,quads=geo[k]
            if cand:break
        kind='V1' if n%2==0 else 'V2';jp,jn=rng.sample(cand,2);mode=rng.choices(['whole','mid','none'],[.5,.3,.2])[0];level=rng.uniform(2,12);seeds=[rng.randrange(1<<30),rng.randrange(1<<30)]
        before_shape=rng.getstate();sh=ns['shapes'](rng,kind);amp={kk:rng.uniform(*v) for kk,v in ns['P'][kind].items()};before_texture=rng.getstate(); s=ns['frame_scale'](quads,61.)
        # 判定原 texture 是否消耗三次亂數用實際投影圖層，不用假定每片都有可見暗邊。
        H,W=int(objs[0]['h']),int(objs[0]['w']); shw=(max(1,round(H*s)),max(1,round(W*s))) if s<1 else (H,W); scale=np.array([shw[1]/W,shw[0]/H],np.float32);qp,qn=quads[jp]*scale,quads[jn]*scale
        L=ns['warp_layer'](ns['layer_for'](sh,kind,amp,True),qp,shw)+ns['warp_layer'](ns['layer_for'](sh,kind,amp,False),qn,shw)
        if (abs(L)>1).any():rng.uniform(3,7);rng.randrange(1<<30);rng.uniform(1.5,3.)
        i=n0+2*n;fr=Path(k).stem;check(rows[i]['key']==f'synth/{fr}/{jp}/pos_{kind}' and rows[i+1]['key']==f'synth/{fr}/{jn}/neg_{kind}','original manifest replay mismatch: '+str(i))
        sides=tuple(float(v) for v in sh['sides']); sidecount=sum(v>0 for v in sides);stats[kind,sidecount]+=1
        if i in eligible:estats[kind,sidecount]+=1
        infos[i]=(k,jp,jn,kind,mode,level,seeds,before_shape,amp,before_texture,sides,sidecount)
        x0,y0,x1,y1=sh['bounds'];cx=(x0+x1)/2;cy=(y0+y1)/2;margins[i]=min(cx,100-cx,cy,60-cy)
    chosen=[];used=set()
    if not save_labels:
        shown=sel[3]['source_index'];check(infos[shown][3]=='V2','④ is not shadow family'); chosen=[shown];used.add(Path(infos[shown][0]).stem)
    # 補看的三例固定規則：另一個單邊、兩個雙邊，各用不同背景。優先選未供新版訓練的背景，組內按鍵雜湊，不按輸出挑。
    for sc in (() if save_labels else (1,2,2)):
        candidates=[i for i,a in infos.items() if a[3]=='V2' and a[-1]==sc and margins[i]>=20 and Path(a[0]).stem not in used] # 避免把面板外緣誤認成熱點的暗邊；不依模型輸出選擇。
        pick=min(candidates,key=lambda i:(i in eligible,sha(('side-review|'+str(i)).encode()))); chosen.append(pick);used.add(Path(infos[pick][0]).stem)
    def regen(i):
        k,jp,jn,kind,mode,delta,seeds,ss,amp,st,sides,count=infos[i]; qr=geo[k][1]; gr=cv2.imread(str(ns['tr']/'IR/image'/Path(k).name),cv2.IMREAD_GRAYSCALE).astype(np.float32); lvl=min(250.,float(np.percentile(gr,99.5))+delta)
        for j,sd in zip((jp,jn),seeds,strict=True):gr=ns['brighten'](gr,qr[j],mode,lvl,random.Random(sd))
        rg=random.Random();rg.setstate(ss); sh=ns['shapes'](rg,kind);sc=ns['frame_scale'](qr,61.); H,W=gr.shape; g=cv2.resize(gr.astype(np.uint8),(max(1,round(W*sc)),max(1,round(H*sc))),interpolation=cv2.INTER_AREA) if sc<1 else gr.astype(np.uint8)
        scale=np.array([g.shape[1]/W,g.shape[0]/H],np.float32); qp,qn=qr[jp]*scale,qr[jn]*scale; warp=ns['warp_layer']; tile=ns['warp_module']; pos=ns['layer_for'](sh,kind,amp,True); neg=ns['layer_for'](sh,kind,amp,False); L=warp(pos,qp,g.shape)+warp(neg,qn,g.shape)
        basegray=ns['lut'].to_gray(ns['render_he_pseudocolor'](g,ns['lut'].palette,95,4)).astype(np.float32)
        def tex(layer):rd=random.Random();rd.setstate(st);return ns['texture'](basegray,layer,rd)
        full=tex(L); raw=tile(full,qp,80,128);check(np.array_equal(raw,ar[i,0]) and np.array_equal(tile(full,qn,80,128),ar[i+1,0]),'original pixels differ: '+str(i))
        if save_regions:
            edge=sh['band'] if kind=='V2' else sh['ring']; posmask=np.maximum(sh['sq0'],edge); negmask=edge if kind=='V2' else np.zeros_like(edge)
            patches=[]; truncated=[]
            for z,q in ((posmask,qp),(negmask,qn)):
                val=tile(warp(z,q,g.shape),q,80,128);patches.append(np.clip(np.rint(255*val),0,255).astype(np.uint8));truncated.append(bool((q.min(0)<0).any() or (q.max(0)>np.array([g.shape[1]-1,g.shape[0]-1])).any()))
            return patches,truncated
        if save_labels:return
        # 只移除本片正例的暗帶；亮芯、光暈、格紋、同影格另一片及亂數狀態都相同。
        dark=warp(amp['band']*sh['band'],qp,g.shape); blank=tile(tex(L+dark),qp,80,128);band=tile(dark,qp,80,128); sq=tile(warp(sh['sq0'],qp,g.shape),qp,80,128); check(sq.max()>.5 and band.max()>1,'empty original side/spot')
        return raw,blank,band,sq
    if save_regions:
        ids=[]; masks=[]; clips=[]; zero=Counter(); first=[]
        for i in sorted(infos):
            (mp,mn),cl=regen(i);check(infos[i][3]!='V1' or mn.max()==0,'unintended V1 negative mask');ids.extend((i,i+1));masks.extend((mp,mn));clips+=cl
            for j,(w,isclip) in enumerate(zip((mp,mn),cl,strict=True)):
                if not w.any() and (j==0 or infos[i][3]=='V2'):
                    zero[(infos[i][3],j,isclip)]+=1
                    if len(first)<5:first.append((i+j,isclip))
        dest=store/'lcond_2f_roi_v1.npz';check(not dest.exists(),'existing ROI file');np.savez_compressed(dest,ids=np.array(ids),roi=np.stack(masks),truncated=np.asarray(clips));print(json.dumps({'rows':len(ids),'sha256':sha(dest.read_bytes()),'empty_intended_requires_exclusion':{str(k):v for k,v in zero.items()},'examples':first}));return
    if save_labels:
        out={}; manifest_hash=sha((d/'manifest_IR.csv').read_bytes());check(manifest_hash=='acb616c64340c72f6e7e965368cc99ed129dd24ffc02ad25e6428b99b9000cf6','wrong manifest')
        for i,v in infos.items():
            if v[3]=='V2':
                regen(i);out[str(i)]={'key':rows[i]['key'],'n_sides':v[-1]}
        check(len(out)==750,'not all shadows verified'); payload={'format':'partial_sides_v1','manifest_sha256':manifest_hash,'rows':out,'checked_v2_pairs':len(out),'simulator_sha256':SRC_HASH}; raw=json.dumps(payload,sort_keys=True,separators=(',',':')).encode(); dest=store/'lcond_side_labels_v1.json'
        if dest.exists():check(dest.read_bytes()==raw,'existing provenance differs')
        else:
            with dest.open('xb') as f:f.write(raw)
        check(dest.read_bytes()==raw,'side evidence failed to persist');print(json.dumps({'sidecar_sha256':sha(raw),'pairs':len(out),'counts':dict(Counter(q['n_sides'] for q in out.values()))}));return
    imgs=[regen(i) for i in chosen]; original=infos[sel[1]['source_index']];check(original[3]=='V1','② is not ring family')
    rel=r/'code_releases/localpair-d7b39464ad5e';sys.path.insert(0,str(rel));import local_pair_renderer as newmod
    from fold_refiner_gpu_probe import card
    dev='cuda' if card()['free_mib']>=6144 else 'cpu'; weights=(olddir/'G_ema.pt',newdir/'renderer_ema.pt');check([sha(v.read_bytes()) for v in weights]==['9d2b16644fe8cab512da325ee770fe0a5d2ec1b6156a63ab5fe42495d1bc27df','ced45fb4f94dae4c0436a1204f1a96f0e1d5ed18bd1761c9e824099b41640356'],'weight mismatch'); orig=(r/'code_releases/hardneg-fb291de/gan_refine_2f.py').read_bytes();check(sha(orig)=='7c0bd2a46bdefb4b441831008aab1a052627e64a268bfffd6724923dd3154fd7','old net mismatch'); defs=orig.decode(); ops={'torch':torch,'nn':nn,'F':F}; exec(defs[defs.index('class ResBlock'):defs.index('def d_net')],ops)
    old=ops['Gen'](64,9).to(dev).eval();new=newmod.Generator().to(dev).eval()
    for g,p in zip((old,new),weights,strict=True):g.load_state_dict(torch.load(p,map_location='cpu',weights_only=True));g.requires_grad_(False)
    with np.load(newdir/'style_bank.npz',allow_pickle=False) as f:bank=tuple(torch.from_numpy(f[k]).to(dev) for k in ('cuts','detail','table'))
    @torch.inference_mode()
    def render(im):
        t=torch.from_numpy(im.copy()[None]).to(dev);x=t[:,None].float()/127.5-1;oy=torch.where((t<=8)[:,None],x,old(x)); ov=((oy[0,0]+1)*127.5).round().byte().cpu().numpy(); v=newmod.to_img(t); z=new(v,newmod.style_for(newmod.summary(newmod.bands(v)),bank));return [im,ov,(z[0,0]*255).round().byte().cpu().numpy()]
    data=[]; allpics=[]; zooms=[]
    for ix,(raw,off,band,sq) in zip(chosen,imgs,strict=True):
        onv=render(raw); offv=render(off); w=band/np.sum(band); z=[round(float(((q.astype(float)-p.astype(float))*w).sum()),2) for p,q in zip(onv,offv,strict=True)]; ys,xs=np.nonzero(sq>.45);cy,cx=int(np.round(ys.mean())),int(np.round(xs.mean())); top=max(0,min(128-36,cy-18)); left=max(0,min(80-36,cx-18)); allpics.append(onv);zooms.append((top,left));data.append({'source_idx':ix,'source_key':rows[ix]['key'],'held_background':ix not in eligible,'sides':infos[ix][-2],'drawn_sides':infos[ix][-1],'injected_strength_on_mask_input_old_new':z,'crop_center_xy':[cx,cy]});check(ix==shown or min(cx,79-cx,cy,127-cy)>=18,'zoom could conflate exterior board edge with heat-spot edge')
    with np.load(newdir/'review.npz',allow_pickle=False) as z:
        check(int(z['ids'][3])==shown and np.array_equal(z['before'][3],imgs[0][0]) and np.max(abs(z['after'][3].astype(int)-allpics[0][2].astype(int)))<=1,'shown new ④ mismatch')
    with np.load(olddir/'samples.npz',allow_pickle=False) as z:check(np.max(abs(z['after'][sel[3]['sample']].astype(int)-allpics[0][1].astype(int)))<=1,'shown old ④ mismatch')
    # 上下同一小塊、同一灰階；不畫框或箭頭在圖上，以免和要看的暗邊混淆。
    fonts=Path(os.environ['WINDIR'])/'Fonts'; font=lambda n,bd=False:ImageFont.truetype(str(fonts/('msjhbd.ttc' if bd else 'msjh.ttc')),n); W,H=750,570
    img=Image.new('RGB',(W,H),'white');dr=ImageDraw.Draw(img);imlist=[]
    def txt(x,y,t,n,bd=False,fill='#24323a'):
        f=font(n,bd);check(dr.textbbox((x,y),t,font=f)[2]<W-8,'heading too wide');dr.text((x,y),t,font=f,fill=fill)
    txt(20,9,'只看熱點旁的部分黑邊',29,True);txt(20,54,'第一欄是上次的④；後三欄按原始畫法抽取，避開整片板的外緣。',18)
    for k,(idx,lab,col) in enumerate(((0,'上：原始合成輸入（還沒精修）','#375d6b'),(2,'下：新版輸出（同一位置）','#834224'))):
        yy=90+232*k;txt(20,yy,lab,23,True,col)
        for j,(v,(y,x),item) in enumerate(zip(allpics,zooms,data,strict=True)):
            xx=20+j*182;patch=v[idx][y:y+36,x:x+36];t=Image.fromarray(patch).resize((144,144),Image.Resampling.NEAREST).convert('RGB');img.paste(t,(xx,yy+68));imlist.append((xx,yy+68,patch));txt(xx,yy+40,('原④・' if j==0 else '')+('單側陰影' if item['drawn_sides']==1 else '兩側陰影'),18)
    bb=io.BytesIO();img.save(bb,format='PNG');png=bb.getvalue()
    with Image.open(io.BytesIO(png)) as verify:
        for x,y,patch in imlist:check(np.array_equal(np.asarray(verify.crop((x,y,x+144,y+144)).convert('L')),np.repeat(np.repeat(patch,4,0),4,1)),'sheet differs')
    raw={'eligible_positive_types':dict(pool),'original_recipe_counts':{str(k):v for k,v in stats.items()},'eligible_recipe_counts':{str(k):v for k,v in estats.items()},'preview_four':[x['family'] for x in sel[:4]],'verified_pair_keys':1500,'verified_s61_tiles':2*len(data),'spot_examples':data,'png_sha256':sha(png),'png':base64.b64encode(png).decode('ascii')};print(json.dumps(raw))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);m=ap.add_mutually_exclusive_group(required=True);m.add_argument('--pack',type=Path);m.add_argument('--run',action='store_true');m.add_argument('--side-labels',action='store_true');m.add_argument('--regions',action='store_true');a=ap.parse_args()
    if a.pack:pack(a.pack)
    else:run(save_labels=a.side_labels or a.regions,save_regions=a.regions)
