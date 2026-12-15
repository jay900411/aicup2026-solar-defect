"""只作產圖位置診斷。用相同的合成黑邊亮方塊，分別放在同一個訓練背景不同位置。
不產訓練資料、不更新模型、不推斷官方逐張標記。--sheet 在 JSON 結果中附內部診斷疊圖。
"""
import argparse,base64,csv,hashlib,io,json,math,sys
from collections import Counter,defaultdict
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

POS={'C':(40,64),'L':(11,64),'R':(68,64),'T':(40,11),'B':(40,116),'BR':(68,116)}
SIDES=('L','R','T','B')

def sha(data):return hashlib.sha256(data).hexdigest()
def load(p):return json.loads(p.read_bytes())
def need(ok,msg):
    if not ok:raise ValueError(msg)

def pattern(strength):
    q=np.zeros((17,17),np.float32); yy,xx=np.mgrid[-8:9,-8:9]; d=np.maximum(abs(yy),abs(xx)); q[d<=6]=.16; q[d<=5]=-.55; q[d<=3]=1; q=cv2.GaussianBlur(q,(5,5),.65); return np.rint(q*strength).astype(np.int16)

def window(im,name):
    x,y=POS[name];return im[...,y-8:y+9,x-8:x+9]

def injected(image,p,site):
    a=image.astype(np.int16); window(a,site)[:]+=p; assert a.min()>=0 and a.max()<=255;return a.astype(np.uint8)

def projection(delta,p,at):
    # 去視窗的固定偏移；1 表示保留了輸入的同形亮芯／暗邊對比，不是命中機率。
    k=p.astype(np.float64)-p.mean();return float(np.sum(window(delta,at)*k)/np.sum(p*k))

def edge_lightening(raw,pred):
    # 同面積視窗各自量新增的局部亮起，不以整圈邊界的最大值去比一個小中央。
    m=(raw>8).astype(np.float32); take=pattern(40)!=0
    def local(a,k):
        den=cv2.blur(m,(k,k)); return cv2.blur(a.astype(np.float32)*m,(k,k))/np.maximum(den,1e-6)
    d=(local(pred,3)-local(pred,17))-(local(raw,3)-local(raw,17))
    return {s:float(np.sort(np.maximum(window(d,s)[take],0))[-max(1,take.sum()//10):].mean()) for s in POS}

def summary(vals):
    a=np.asarray(vals,float);return {'n':len(a),'median':round(float(np.median(a)),3),'q25':round(float(np.quantile(a,.25)),3),'q75':round(float(np.quantile(a,.75)),3)}

def second_case(before, infer, want_sheet):
    # 僅在原始人造②做診斷，不碰展示用檔案或任何測試圖。位置從來源圖決定、固定後才比較輸出。
    raw=before[1]; mask=np.zeros(raw.shape,np.uint8);mask[59:85,49:71]=255;lo=np.zeros_like(mask);lo[59:85,10:32]=255
    rm1=cv2.inpaint(raw,mask,4,cv2.INPAINT_TELEA);rm2=cv2.inpaint(raw,mask,4,cv2.INPAINT_NS);sham=cv2.inpaint(raw,lo,4,cv2.INPAINT_TELEA)
    for z,ms in ((rm1,mask),(rm2,mask),(sham,lo)):need(np.array_equal(z[ms==0],raw[ms==0]) and np.array_equal(z[100:124,64:79],raw[100:124,64:79]),'intervention leaked outside selected source window')
    ins=np.stack((raw,rm1,rm2,sham));o,n=infer(ins)
    def contrast(a):
        f=a.astype(float);core=f[67:74,57:64];ring=np.ones((15,15),bool);ring[2:-2,2:-2]=False;return round(float(core.mean()-f[63:78,53:68][ring].mean()),2)
    def br(a):
        roi=a[100:124,64:79];return round(float(np.quantile(roi,.9)),2)
    def delta(a): return round(float(np.abs(a[0,100:124,64:79].astype(float)-a[1:,100:124,64:79].astype(float)).mean((1,2)).max()),2)
    out={'variants':['unmodified','square_removed_telea','square_removed_ns','other_region_sham'],'core_minus_frame_gray':{k:[contrast(z) for z in a] for k,a in [('input',ins),('old',o),('new',n)]},'bottom_right_q90_gray':{k:[br(z) for z in a] for k,a in [('input',ins),('old',o),('new',n)]},'max_of_three_bottom_right_mean_abs_change':{'old':delta(o),'new':delta(n)}}
    if want_sheet:
        from PIL import Image,ImageDraw
        page=Image.new('RGB',(4*123,3*214),'white');dr=ImageDraw.Draw(page)
        for r,pics in enumerate((ins,o,n)):
            for c,img in enumerate(pics):
                t=Image.fromarray(img).resize((120,192),Image.Resampling.NEAREST).convert('RGB');dd=ImageDraw.Draw(t);dd.rectangle((49*1.5,59*1.5,70*1.5,84*1.5),outline='#66ceb1');dd.rectangle((64*1.5,100*1.5,78*1.5,123*1.5),outline='#db6d32');page.paste(t,(123*c,214*r+19));dr.text((123*c+1,214*r+1),('raw','old','new')[r]+' '+('as is','no box 1','no box 2','sham')[c],fill='black')
        buf=io.BytesIO();page.save(buf,format='PNG');out['diagnostic_png']=base64.b64encode(buf.getvalue()).decode()
    print(json.dumps(out))


def runtest(sheet,case_two=False):
    root=Path(sys.executable).parents[2]; runs=root/'runs'; store=runs/'research_20261202'; base=runs/'synth_keep/aicup_synth'; new=store/'local_pair_R1b/candidate'; old=base/'gan2f_source_folds/G04/g1'
    rel=root/'code_releases/localpair-d7b39464ad5e'; need(sha((rel/'bundle.json').read_bytes())=='d7b39464ad5e659c56947824d9177e2facc2c655b2994a9535a25dce6061da5a','wrong new release'); sys.path.insert(0,str(rel));import local_pair_renderer as mod
    orig=(root/'code_releases/hardneg-fb291de/gan_refine_2f.py').read_bytes();need(sha(orig)=='7c0bd2a46bdefb4b441831008aab1a052627e64a268bfffd6724923dd3154fd7','wrong old network'); core=orig.decode('utf-8');ns={'torch':torch,'nn':nn,'F':F};exec(core[core.index('class ResBlock'):core.index('def d_net')],ns)
    weights=[old/'G_ema.pt',new/'renderer_ema.pt'];need([sha(p.read_bytes()) for p in weights]==['9d2b16644fe8cab512da325ee770fe0a5d2ec1b6156a63ab5fe42495d1bc27df','ced45fb4f94dae4c0436a1204f1a96f0e1d5ed18bd1761c9e824099b41640356'],'unexpected checkpoints'); torch.set_num_threads(2);torch.manual_seed(70414)
    # 小批次唯讀；若共享卡餘量不足則用 CPU，不停止別人的程序。
    from fold_refiner_gpu_probe import card
    device='cuda' if card()['free_mib']>=6144 else 'cpu'; gs=ns['Gen'](64,9).to(device).eval();gn=mod.Generator().to(device).eval()
    for g,p in zip((gs,gn),weights):g.load_state_dict(torch.load(p,map_location='cpu',weights_only=True),strict=True);g.requires_grad_(False)
    with np.load(new/'style_bank.npz',allow_pickle=False) as f:bank=tuple(torch.from_numpy(f[k]).to(device) for k in ('cuts','detail','table'))
    @torch.inference_mode()
    def infer(ims):
        a=torch.from_numpy(ims.copy()).to(device); z=a.float()[:,None]/127.5-1; yo=torch.where((a<=8)[:,None],z,gs(z));yo=((yo[:,0]+1)*127.5).round().clamp(0,255).byte().cpu().numpy(); v=mod.to_img(a); zn=gn(v,mod.style_for(mod.summary(mod.bands(v)),bank));yn=(zn[:,0]*255).round().byte().cpu().numpy();return yo,yn
    # 確認讀的正是已目視過的兩份輸出。
    with np.load(new/'review.npz',allow_pickle=False) as f: before=f['before']; shown_new=f['after']; review_ids=f['ids'].tolist()
    sel=load(store/'g04_refit_7c0986985dac/review_v1/selection.json')['source_tiles'];need(review_ids==[v['source_index'] for v in sel],'different subjects')
    with np.load(old/'samples.npz',allow_pickle=False) as f:shown_old=f['after'][[v['sample'] for v in sel]]
    # 先從一張量小批推論，不直接放大。
    o1,n1=infer(before[1:2]);need(np.abs(o1[0].astype(int)-shown_old[1]).max()<=1 and np.abs(n1[0].astype(int)-shown_new[1]).max()<=1,'shown case 2 replay mismatch')
    if device=='cuda':need(torch.cuda.max_memory_allocated()<2*1024**3 and card()['free_mib']>=4096,'small inference headroom')
    if case_two:return second_case(before,infer,sheet)
    src=base/'merged2f_s61'; rows=list(csv.DictReader((src/'manifest_IR.csv').open(encoding='utf-8-sig'))); arr=np.load(src/'crops_IR.npy',mmap_mode='r',allow_pickle=False);blocked={rows[j]['key'].split('/')[1] for j in review_ids}; high=pattern(40); nonzero=high!=0
    groups=defaultdict(list);eligible=Counter();pool=Counter(); excluded={}
    for r in rows:
        if r['group'] in ('EXT','G04') or r['frame'] in blocked or r['label']!='solar_panel' or int(r['obj'])%2:continue
        g=r['group'];pool[g]+=1;i=int(r['idx']);x=arr[i,0];ok=True
        for pos in POS:
            w=window(x,pos)[nonzero].astype(np.int16);u=w+high[nonzero]
            if min(w.min(),u.min())<=8 or u.max()>255:
                ok=False; why='black/too dark' if min(w.min(),u.min())<=8 else 'would clip high'
                if sheet and why not in excluded:excluded[why]=(x.copy(),pos)
                break
        if ok:eligible[g]+=1;groups[g].append((sha(('place1|'+r['frame']+'|'+r['obj']).encode()),r['frame'],i))
    inputs=[]
    for g,items in sorted(groups.items()):
        fr=set()
        for _,frame,i in sorted(items):
            if frame in fr:continue
            fr.add(frame);inputs.append((g,frame,np.asarray(arr[i,0])))
            if len(fr)==4:break
    need(len(inputs)>=20,'insufficient usable matched backgrounds');flat=[]
    for c in (96,160):
        im=np.full((128,80),c,np.uint8);im[:2,:]=im[-2:,:]=im[:,:2]=im[:,-2:]=0;flat.append(('flat',str(c),im))
    report={}; all_rows=defaultdict(list); diagnostic=[]; base_rows=defaultdict(list); extra_viz=[]; png=None
    ctl=flat[0][2]; delta=edge_lightening(ctl,injected(ctl,pattern(40),'BR')); need(delta['BR']>5 and abs(delta['C'])<.01,'edge lightening positive control'); need(max(edge_lightening(ctl,ctl).values())==0,'edge lightening identity control')
    for typ,frame,bg in inputs+flat:
        zero=infer(bg[None]);
        for i,name in enumerate(('old','new')):
            q=edge_lightening(bg,zero[i][0]); base_rows[typ=='flat',name].append(q)
            if sheet and typ!='flat' and name=='new':extra_viz.append((np.mean([q[z] for z in SIDES])-q['C'],[bg,zero[0][0],zero[1][0]]))
        for st in (16,40):
            p=pattern(st); variants=np.stack([injected(bg,p,site) for site in POS]); actual=variants.astype(np.int16)-bg;need(all(abs(projection(x,p,k)-1)<1e-6 for x,k in zip(actual,POS,strict=True)),'identity control');need(projection(actual[-1],p,'C')==0 and abs(projection(actual[-1],p,'BR')-1)<1e-6,'relocated control')
            out=[[],[]]
            for j in range(0,len(variants),3):
                z=infer(variants[j:j+3]);out[0].extend(z[0]);out[1].extend(z[1])
            for k,name in enumerate(('old','new')):
                delta=np.stack(out[k]).astype(float)-zero[k][0].astype(float); gains={site:projection(d,p,site) for site,d in zip(POS,delta,strict=True)}
                edges=np.mean([gains[s] for s in SIDES]); cross=max(projection(delta[0],p,s) for s in (*SIDES,'BR'))
                all_rows[typ=='flat',name,st].append((typ,gains,edges,cross));
            if typ!='flat' and st==40 and sheet:
                # 只供檢查量到的位置；保留一張真背景＋中央與右下反例，再依新模型側/中央差排序選兩端。
                v=all_rows[False,'new',st][-1];diagnostic.append((v[2]-v[1]['C'],[bg,variants[0],out[0][0],out[1][0],variants[-1],out[1][-1]]))
    if sheet:
        from PIL import Image,ImageDraw
        q=sorted(diagnostic,key=lambda k:k[0]);can=Image.new('RGB',(6*126,5*218),'white');draw=ImageDraw.Draw(can)
        for j,row in enumerate((q[0],q[len(q)//2],q[-1])):
            for c,im in enumerate(row[1]):
                xx,yy=c*126,j*218;tile=Image.fromarray(im).resize((120,192),Image.Resampling.NEAREST).convert('RGB'); td=ImageDraw.Draw(tile);site='C' if c in (1,2,3) else ('BR' if c in (4,5) else None)
                if site:
                    x,y=POS[site];td.rectangle(((x-8)*1.5,(y-8)*1.5,(x+8)*1.5,(y+8)*1.5),outline='#00e6a0',width=1)
                can.paste(tile,(xx,yy+20));draw.text((xx+1,yy+1),('base','input C','old C','new C','input BR','new BR')[c],fill='black')
        order=sorted(extra_viz,key=lambda k:k[0])
        for i,(_,imgs) in enumerate((order[0],order[-1])):
            for j,im in enumerate(imgs):
                xx=(3*i+j)*126;yy=3*218; can.paste(Image.fromarray(im).resize((120,192),Image.Resampling.NEAREST),(xx,yy+20));draw.text((xx+1,yy+1),'no spot '+('input','old','new')[j],fill='black')
        for i,(why,(im,site)) in enumerate(excluded.items()):
            xx=i*126; yy=4*218; tile=Image.fromarray(im).resize((120,192),Image.Resampling.NEAREST).convert('RGB'); td=ImageDraw.Draw(tile); x,y=POS[site]; td.rectangle(((x-8)*1.5,(y-8)*1.5,(x+8)*1.5,(y+8)*1.5),outline='#e14b32',width=2);can.paste(tile,(xx,yy+20));draw.text((xx+1,yy+1),why,fill='black')
        buf=io.BytesIO();can.save(buf,format='PNG');png=base64.b64encode(buf.getvalue()).decode()
    for (isflat,name,st),values in all_rows.items():
        grp=defaultdict(list)
        for g,v,e,c in values:grp[g].append(e-v['C'])
        report[f'{"flat" if isflat else "real"}/{name}/{st}']={'by_position':{pos:summary([v[pos] for _,v,_,_ in values]) for pos in POS},'side_minus_center':summary([e-v['C'] for _,v,e,_ in values]),'edge_gain_gt_center_by_point1':int(sum(e>v['C']+.1 for _,v,e,_ in values)),'center_gain_ge_half':sum(v['C']>=.5 for _,v,e,_ in values),'center_response_gt_edge_windows':sum(v['C']>c for _,v,_,c in values),'edge_windows_with_center_injection_max':summary([c for _,v,_,c in values]),'median_paired_delta_by_flight':{g:round(float(np.median(v)),3) for g,v in grp.items()}}
    baseline={}
    for (flat_case,name),vals in base_rows.items():
        baseline[f'{"flat" if flat_case else "real"}/{name}']={'site':{s:summary([v[s] for v in vals]) for s in POS},'four_sides_minus_C':summary([np.mean([v[s] for s in SIDES])-v['C'] for v in vals]),'n_sides_mean_gt_C':int(sum(np.mean([v[s] for s in SIDES])>v['C'] for v in vals))}
    print(json.dumps({'device':device,'rows_in_pool':dict(pool),'eligible_no_clip':dict(eligible),'selected_by_flight':dict(Counter(x[0] for x in inputs)),'fixed_window_positions_xy':POS,'counts_are_views_not_independent_physical_panels':True,'checks':report,'without_injected_spot':baseline,'diagnostic_png':png}))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--sheet',action='store_true');ap.add_argument('--case-two',action='store_true');a=ap.parse_args();runtest(a.sheet,a.case_two)
