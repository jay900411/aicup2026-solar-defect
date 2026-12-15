"""擴充先標記再產圖的資料，不訓練。核准的 224 張原封不動，新增來源另行目視。
--pack 產生封存安裝程式；資料環境 --build 先鎖名單，再把既有產圖權重用在全量來源。
"""
import argparse, base64, hashlib, io, json, os, random, shutil, sys, zipfile
from collections import Counter, defaultdict
from pathlib import Path

GEN_HASH='a15a196ad0b3f6b85cbc6f8f08c3f379b277fe98fed2f6f2acf889644dbfc20d'
LEDGER='cf536d19f9ad8ad5ccc8ebdcf3c763b0d03f408d43c040d70cdb1360fe280dd4'
OLD_ZIP='d7df9daa868582d35b38e743063e4f16dee3325df6cf72aae9fc3e186b8ce937'
OLD_AUDIT='c411a45f0b16705d34fbe0775bde476fd01e2705aa937549f05dbc64b40deea3'
WEIGHTS='e11c36fbbf7cfc4ef00ce69b14d138609cc6fa0270cb1c554f3929b357b3c477'
STYLE='b312f89dc98fb7a0e1b66c9a1dfccbddbe9f5e8745489d3b5c3d820fdc3875fe'
TYPES=('cells','substring','ring','one_side','two_sides','broken_ring','region_cell','glare','streak','shadow_only','no_added_lesion','bright_region')
SHOW=('亮格','局部長條','環形暗框','單側陰影','兩側陰影','亮區斷續框','亮區局部發熱','圓團亮斑','亮帶','只有陰影','未加局部瑕疵','大片亮區')

def need(ok,msg):
    if not ok: raise ValueError(msg)
def enc(v):return json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def dg(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(x) for x in p.read_bytes().splitlines()]
def new(p,b):
    with p.open('xb') as f:f.write(b)
    need(dg(p)==sha(b),'file readback mismatch: '+p.name)

def cohort(rows,old,excluded):
    by={r['id']:r for r in rows};need(len(by)==len(rows),'duplicate source IDs');hold={r['component'] for r in rows if r['split']!='train'};hf={r['frame'] for r in rows if r['split']!='train'};use=[];seen=set()
    def add(r,view):
        k=r['id'];need(k not in seen and k not in excluded and r['split']=='train' and r['group']!='G04' and r['frame'] not in hf and r['component'] not in hold and view in ('native','s61'),'source ineligible or held out: '+k);seen.add(k);use.append((k,view))
    for q in old:
        if q['role']=='staged_train':add(by[q['prelabel']['id']],q['source_view'])
        else:need(q['role'] in ('core','detail') and by[q['prelabel']['id']]['split']!='train','unexpected original role')
    for r in sorted(rows,key=lambda v:v['id']):
        if r['split']=='train' and r['source']=='synthetic' and r['id'] not in seen and r['id'] not in excluded:add(r,'s61')
    return use

def batches(banks,source_keys,seed,steps,quota=32):
    need(len(banks)==4 and steps>0 and quota>0,'invalid strata');rngs=[random.Random(f'pool-v1/{seed}/stratum/{i}') for i in range(4)]; mix=random.Random(f'pool-v1/{seed}/slots');pools=[list(b) for b in banks];all_ix=[i for b in pools for i in b];need(len(set(all_ix))==len(all_ix),'one row in multiple strata')
    for b in pools:need(len({source_keys[i] for i in b})==len(b) and len(b)>=quota,'insufficient distinct members for a full batch')
    curs=[len(b) for b in pools]
    for step in range(steps):
        used=set(); batch=[]
        for g,pool in enumerate(pools):
            got=0;attempt=0
            while got<quota:
                need(attempt<2*len(pool)+quota,'cannot draw distinct sources across strata');attempt+=1
                if curs[g]==len(pool):rngs[g].shuffle(pool);curs[g]=0
                idx=pool[curs[g]];curs[g]+=1;k=source_keys[idx]
                if k in used:continue
                used.add(k);batch.append(idx);got+=1
        mix.shuffle(batch);yield batch

def schedules(out,fit,ncommon,nsmall):
    import numpy as np
    keys=[r['id'] for r in fit];uniq={k:i for i,k in enumerate(sorted(set(keys)))};uid=np.array([uniq[k] for k in keys]);kind=np.array([(0 if r['role']=='official' else 2)+(r['label']=='solar_panel') for r in fit]);report={}; schedule={};steps=1920
    for seed in range(3):
        common0=None
        for scale,end in [('small',ncommon+nsmall),('full',len(fit))]:
            pools=[np.flatnonzero(kind[:end]==g).tolist() for g in range(4)];p=np.asarray(list(batches(pools,keys,seed,steps)),np.int32);need(p.shape==(steps,128) and np.all(p>=0) and np.all(p<end),'bad batch table');k=kind[p];need(all(np.all((k==g).sum(1)==32) for g in range(4)) and np.all(np.diff(np.sort(uid[p],axis=1),axis=1)>0),'wrong per-batch labels/roles or repeated source');need(np.array_equal(np.unique(p),np.arange(end)),'not all eligible training rows drawn');c=p[k<2].reshape(steps,64)
            if common0 is not None:need(np.array_equal(c,common0),'changed common official draws between scales')
            common0=c;name=f'{scale}_seed{seed}';schedule[name]=p;report[name]={'steps':steps,'batch':128,'drawn_unique_rows':end,'hot_per_batch':64,'normal_per_batch':64,'draws_sha256':sha(p.tobytes()),'common_official_draws_sha256':sha(c.tobytes())}
    with (out/'batch_indices.npz').open('xb') as f:np.savez_compressed(f,**schedule)
    with np.load(out/'batch_indices.npz',allow_pickle=False) as z:need(set(z.files)==set(schedule) and all(np.array_equal(z[k],v) for k,v in schedule.items()),'stored schedules changed')
    return report

def pack(dst):
    me=Path(__file__).resolve(); files={me.name:me.read_bytes(),'protocol.md':(me.parents[2]/'docs/spec/labelled-source-scale.md').read_bytes()};files['bundle.json']=enc({k:sha(v) for k,v in files.items()});tag='solar-source-scale-'+sha(files['bundle.json'])[:12]; installer="""import base64,hashlib,json,sys
from pathlib import Path
D=Path(sys.executable).parents[2]/'code_releases'/TAG;B={k:base64.b64decode(v,validate=True) for k,v in PAYLOAD.items()};H=lambda b:hashlib.sha256(b).hexdigest();I=json.loads(B['bundle.json'])
if D.name!='solar-source-scale-'+H(B['bundle.json'])[:12] or not all(H(B[k])==v for k,v in I.items()):raise ValueError('release digest mismatch')
if not D.exists():
 D.mkdir()
 for k,v in B.items():
  with (D/k).open('xb') as f:f.write(v)
if set(B)!={p.name for p in D.iterdir()} or any((D/k).read_bytes()!=v for k,v in B.items()):raise ValueError('existing release differs')
print('staged',D.name)
""".replace('TAG',repr(tag)).replace('PAYLOAD',repr({k:base64.b64encode(b).decode() for k,b in files.items()}));new(dst,installer.encode());print(tag)

def build():
    import numpy as np
    import torch
    from PIL import Image
    root=Path(sys.executable).parents[2];store=root/'runs/research_20261202';out=store/'solar_source_scale_L1_v1';base=store/'labelled_gan_L1';prior=store/'solar_hotspot_L1_224_v1';rel=root/'code_releases'/('lcond-'+GEN_HASH[:12]);me=Path(__file__).resolve().parent
    need(not out.exists() and root.drive.upper()!='C:' and shutil.disk_usage(root).free>=2*2**30,'existing output or insufficient data-disk space');need(me.name=='solar-source-scale-'+dg(me/'bundle.json')[:12] and all(dg(me/k)==h for k,h in read(me/'bundle.json').items()),'incorrect source scale release');need(dg(rel/'bundle.json')==GEN_HASH and all(dg(rel/k)==h for k,h in read(rel/'bundle.json').items()),'generator release changed')
    sys.path.insert(0,str(rel)); import lcond_inputs as inp;import lcond_models as models; import local_pair_renderer as prep;from lcond_labels import verify;from fold_refiner_gpu_probe import card,process_memory
    need(dg(base/'paired_audit.json')==OLD_AUDIT and read(base/'state.json')['status']=='verified','no accepted generation witness'); olddone=read(base/'result.json')['arms']['feedback']; modeldir=base/'feedback'; need(dg(modeldir/'generator.pt')==WEIGHTS==olddone['generator.pt'] and dg(modeldir/'styles.npz')==STYLE==olddone['styles.npz'],'wrong generator or style bank')
    rows,receipt=verify(root);by={r['id']:r for r in rows};old,frozen=inp.requests(rows);bank=inp.Images();need(receipt['records_sha256']==LEDGER==frozen['ledger_sha256'],'wrong labels');blocked={r['id'] for r in rows if bank.roi(r)[2]};ids=cohort(rows,old,blocked); oldfit=[q for q in old if q['role']=='staged_train']; oldnames={q['prelabel']['id'] for q in old}; nold=len(oldfit);need(nold==224 and len(ids)==6077 and all(ids[i]==(q['prelabel']['id'],q['source_view']) for i,q in enumerate(oldfit)),'unexpected source coverage');kset={k for k,v in ids};need(kset=={q['prelabel']['id'] for q in oldfit}|{r['id'] for r in rows if r['split']=='train' and r['source']=='synthetic' and r['id'] not in blocked},'same count but different membership')
    # 新審圖獨立於訓練，來源在產圖前決定；不允許用評分高、畫得好的圖替換。
    review=[];used_frames=set()
    for typ in TYPES:
        c=[r for r in rows if r['split']=='quarantine' and r['group']!='G04' and r['source']=='synthetic' and r['subtype']==typ and r['id'] not in blocked|oldnames and r['frame'] not in used_frames];need(c,'no segregated review for '+typ);r=min(c,key=lambda a:sha(('scale-v1-review/'+a['id']).encode()));review.append((r['id'],'s61'));used_frames.add(r['frame'])
    need(set(review).isdisjoint(ids) and not {by[k]['component'] for k,v in review}&{by[k]['component'] for k,v in ids},'review leaks into fit')
    oldzip=base/'delivered/生成圖與原始標記_待審.zip';approval=read(prior/'visual-release.json');need(dg(oldzip)==OLD_ZIP==approval['archive_sha256'] and approval['allowed_count']==nold and approval['arm']=='feedback','expected reviewed batch');oldpics={}
    with zipfile.ZipFile(oldzip) as z:
        meta=[json.loads(v) for v in z.read('labels.jsonl').splitlines()];fitmeta=[m for m in meta if m['role']=='staged_train'];need(len(meta)==240 and len(fitmeta)==224,'old archive roles changed')
        for m,q in zip(fitmeta,oldfit,strict=True):
            k=q['prelabel']['id'];need(m['source_id']==k and m['label']==by[k]['label'] and m['frozen_label_sha256']==q['label_hash'] and q['prelabel']==inp.rowlabel(by[k]),'wrong inherited annotation')
            with Image.open(io.BytesIO(z.read(m['image']))) as im: a=np.asarray(im).copy()
            need(sha(a.tobytes())==m['generated_pixels_sha256'],'old PNG not exact');oldpics[k]=a
    allpairs=ids+review;work=[];source_hashes=set();held_hashes={r[w+'_sha256'] for r in rows if r['split']!='train' for w in ('native','s61')}; reviewout={m['generated_pixels_sha256'] for m in meta if m['role']!='staged_train'}
    for i,(k,view) in enumerate(allpairs):
        r=by[k];lab=inp.rowlabel(r);ph=r[view+'_sha256'];role=('prior_approved' if i<nold else 'expanded_pending' if i<len(ids) else 'review_only');need((role=='review_only')==(r['split']=='quarantine') and (role=='review_only' or (r['split']=='train' and ph not in held_hashes)) and ph not in source_hashes,'duplicate or held-out source image');source_hashes.add(ph);work.append({'seq':i,'role':role,'source_view':view,'source_pixel_sha256':ph,'label_hash':sha(enc(lab)),'prelabel':lab})
    real=[r for r in rows if r['source']=='official' and r['split']=='train'];nreal=len(real);idx=[{'role':'official','id':r['id'],'label':r['label'],'source_split':'train'} for r in real]+[{'role':'paired','id':k,'label':by[k]['label'],'source_split':'train','image_index':i,'source_view':v} for i,(k,v) in enumerate(ids)];priorfit=[r for r in read(prior/'rows.json') if r['role']!='exam'];need([(r['id'],r['label']) for r in priorfit]==[(r['id'],r['label']) for r in idx[:nreal+nold]],'small bank not nested in the full bank')
    out.mkdir();new(out/'requests.jsonl',b''.join(enc(v)+b'\n' for v in work));new(out/'training_index.jsonl',b''.join(enc(v)+b'\n' for v in idx));need(lines(out/'requests.jsonl')==work and lines(out/'training_index.jsonl')==idx,'pre-generation freeze failed');sch=schedules(out,idx,nreal,nold);new(out/'frozen.json',enc({'release':me.name,'generator_release':GEN_HASH,'G':WEIGHTS,'styles':STYLE,'old_zip':OLD_ZIP,'ledger':LEDGER,'requests_sha256':dg(out/'requests.jsonl'),'training_index_sha256':dg(out/'training_index.jsonl'),'schedule_file_sha256':dg(out/'batch_indices.npz'),'schedules':sch,'fit_extra':len(ids),'original_extra':nold,'extra_review_only':len(review),'new_cohort_approved':False}));print('frozen',len(ids),'paired train candidates and',len(review),'review-only outputs',flush=True)
    torch.set_num_threads(2);need(card()['free_mib']>=6144,'insufficient GPU headroom before inference');g=models.LabelGenerator().cuda().eval().requires_grad_(False);g.load_state_dict(torch.load(modeldir/'generator.pt',map_location='cpu',weights_only=True));
    with np.load(modeldir/'styles.npz',allow_pickle=False) as z:style=tuple(torch.from_numpy(z[k]).cuda() for k in ('cuts','detail','table'))
    @torch.inference_mode()
    def draw(sub):
        rr=[by[q['prelabel']['id']] for q in sub];x=np.stack([bank.pixels(r,q['source_view']) for r,q in zip(rr,sub,strict=True)]);t=prep.to_img(torch.from_numpy(x).cuda());roi=prep.to_img(torch.from_numpy(np.stack([bank.roi(r)[0] for r in rr])).cuda());v=torch.tensor([bank.roi(r)[1] for r in rr],device='cuda',dtype=torch.bool);c,st=zip(*[models.tags(r['label'],r['subtype']) for r in rr]);styles=prep.style_for(prep.summary(prep.bands(t)),style);u=(g(t,styles,torch.tensor(c,device='cuda'),torch.tensor(st,device='cuda'),roi,v)[:,0]*255).round().byte().cpu().numpy();need(np.array_equal(u[x<=8],x[x<=8]),'changed protected pixels');return u
    mem=[]
    def room():
        m=process_memory();mem.append(m);need(m['shared_bytes']<=512*2**20 and m['shared_bytes']-mem[0]['shared_bytes']<=256*2**20 and card()['free_mib']>1024,'shared GPU safety stop')
    torch.cuda.reset_peak_memory_stats();one=draw(work[:1]);need(np.abs(one[0].astype(int)-oldpics[work[0]['prelabel']['id']]).max()<=1,'small-batch witness differs');room();outarr=np.lib.format.open_memmap(out/'images.npy',mode='w+',dtype='u1',shape=(len(work),128,80));rec=[];seen=set();held_gen={sha(im.tobytes()) for im in inp.target_images()[0].numpy()};newo=Counter();fams=Counter()
    for s in range(0,len(work),8):
        batch=work[s:s+8];imgs=draw(batch)
        for im,q in zip(imgs,batch,strict=True):
            i=q['seq'];k=q['prelabel']['id'];r=by[k];need(q['prelabel']==inp.rowlabel(r) and sha(enc(q['prelabel']))==q['label_hash'],'annotation changed');hh=sha(im.tobytes());need(hh not in seen and hh not in reviewout and hh not in held_gen and (q['role']=='review_only' or hh not in held_hashes),'duplicate output or exact copy of held reference');seen.add(hh)
            if q['role']=='prior_approved':need(np.array_equal(im,oldpics[k]),'changed previously approved pixels')
            if q['role']=='expanded_pending':newo[r['label']]+=1
            if q['role']!='review_only':fams[r['subtype'],r['label']]+=1
            outarr[i]=im;rec.append(dict(q,image_index=i,image_sha256=hh,original_release=q['role']=='prior_approved',expanded_classifier_released=False))
        if s in (0,8) or s%1024==0:room()
    room();outarr.flush();del outarr;new(out/'image_labels.jsonl',b''.join(enc(v)+b'\n' for v in rec));disk=np.load(out/'images.npy',allow_pickle=False,mmap_mode='r');saved=lines(out/'image_labels.jsonl');need(len(saved)==len(work)==len(disk) and disk.dtype==np.uint8,'missing outputs');
    for i,(v,q) in enumerate(zip(saved,work,strict=True)):
        r=by[q['prelabel']['id']];need(v['seq']==v['image_index']==i and all(v[k]==w for k,w in q.items()) and inp.rowlabel(r)==v['prelabel'] and sha(disk[i].tobytes())==v['image_sha256'] and not v['expanded_classifier_released'],'output pair mismatch')
    members=Counter(by[k]['label'] for k,v in ids);allc=members+Counter(r['label'] for r in real);report={'fit_candidates':len(ids),'prior_approved_and_identical':nold,'expanded_pending':dict(newo),'paired_class_counts':dict(members),'fit_with_official':dict(allc),'official_originals':nreal,'unique_source_ids_in_training_index':len(set(r['id'] for r in idx)),'review_only':len(review),'verified_pairs_including_separate_review':len(saved),'output_pixel_hashes_unique':len(seen),'family_counts':{y+'/'+t:n for (t,y),n in fams.items()},'gpu_dedicated_max_sampled':max(v['dedicated_bytes'] for v in mem),'gpu_shared_max_sampled':max(v['shared_bytes'] for v in mem),'cuda_allocated_peak':torch.cuda.max_memory_allocated(),'new_classifier_trained':False,'new_batch_approved':False,'outputs':{n:dg(out/n) for n in ('frozen.json','requests.jsonl','training_index.jsonl','batch_indices.npz','images.npy','image_labels.jsonl')}};new(out/'COMPLETE.json',enc(report));print(json.dumps(report,ensure_ascii=False),flush=True)

def sheet():
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    r=Path(sys.executable).parents[2];d=r/'runs/research_20261202/solar_source_scale_L1_v1';receipt=read(d/'COMPLETE.json');need(not receipt['new_classifier_trained'] and not receipt['new_batch_approved'] and all(dg(d/k)==h for k,h in receipt['outputs'].items()),'unverified full batch');meta=lines(d/'image_labels.jsonl');imgs=np.load(d/'images.npy',mmap_mode='r',allow_pickle=False);review=[v for v in meta if v['role']=='review_only'];need(tuple(v['prelabel']['subtype'] for v in review)==TYPES,'not fixed review conditions'); ref=r/'runs/research_20261202/g04_refit_7c0986985dac/review_v1/preview.png';need(dg(ref)=='19510ddb00b68df09d3f9572cd84d7cd3d31ac8da20813e5225d447a9c7679c9','unrecognised previously verified real-reference sheet')
    with Image.open(ref) as q:
        orig=q.convert('L');rv=[]
        for i in (0,1,2,3,4,5,6):
            x=27+(i%4)*176;y=137+(i//4)*298;tile=np.asarray(orig.crop((x,y,x+160,y+256)));b=np.ascontiguousarray(tile[::2,::2]);need(np.array_equal(tile,np.repeat(np.repeat(b,2,0),2,1)),'invalid reference tile');rv.append(b)
    fonts=Path(os.environ['WINDIR'])/'Fonts';font=next((fonts/k for k in ('msjh.ttc','msyh.ttc') if (fonts/k).is_file()),None);bd=next((fonts/k for k in ('msjhbd.ttc','msyhbd.ttc') if (fonts/k).is_file()),font);need(font is not None,'font unavailable');W,H=1276,1150;im=Image.new('RGB',(W,H),'white');dr=ImageDraw.Draw(im);checks=[]
    def title(x,y,s,size,b=False,color='#20343e'):
        f=ImageFont.truetype(str(bd if b else font),size);bb=dr.textbbox((x,y),s,font=f);need(bb[2]<W and bb[3]<H,'caption overflow');dr.text((x,y),s,font=f,fill=color)
    def tile(j,y,a):
        x=16+j*179;im.paste(Image.fromarray(a).resize((160,256),Image.Resampling.NEAREST).convert('RGB'),(x,y));checks.append((x,y,a))
    dr.rectangle((0,0,W,6),fill='#215b66');title(16,18,'上區｜段 0 實拍參考',29,True);title(16,63,'沿用之前看過的實拍，沒有逐片的官方答案。上、下兩區不是同一塊板。',21)
    for j,a in enumerate(rv):tile(j,105,a)
    dr.rectangle((0,391,W,397),fill='#8a4c29');title(16,407,'下區｜擴量後的最終合成圖',29,True,'#8a4c29');title(16,453,'按來源標記各抽一例，抽樣在產圖前固定；這 12 張另留審圖，不占訓練名額。',21);title(16,487,'熱點',22,True)
    for j,v in enumerate(review):
        y=548 if j<7 else 875;c=j if j<7 else j-7;a=imgs[v['image_index']];need(sha(a.tobytes())==v['image_sha256'],'wrong preview');tile(c,y,a);title(16+c*179,y-24,SHOW[j],17)
    title(16,812,'正常板（可以有亮斑或亮帶）',22,True); stream=io.BytesIO();im.save(stream,format='PNG');raw=stream.getvalue()
    with Image.open(io.BytesIO(raw)) as p:
        for x,y,a in checks:need(np.array_equal(np.asarray(p.crop((x,y,x+160,y+256)).convert('L')),np.repeat(np.repeat(a,2,0),2,1)),'sheet pixels changed')
    fp=d/'擴量審圖_實拍與最終成品.png'
    if fp.exists():need(fp.read_bytes()==raw,'different existing sheet')
    else:new(fp,raw)
    print(json.dumps({'png':base64.b64encode(raw).decode(),'sha256':sha(raw),'size':[W,H],'fit':receipt['fit_candidates'],'receipt_sha256':dg(d/'COMPLETE.json')}))

def unpack(path,dest):
    q=read(path);b=base64.b64decode(q['png'],validate=True);need(sha(b)==q['sha256'] and b[:8]==b'\x89PNG\r\n\x1a\n' and [int.from_bytes(b[16:20],'big'),int.from_bytes(b[20:24],'big')]==q['size']==[1276,1150] and q['fit']==6077,'bad preview transfer');dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():need(dest.read_bytes()==b,'data at output location differs')
    else:new(dest,b)
    print('preview',sha(b),'receipt',q['receipt_sha256'])

if __name__=='__main__':
    p=argparse.ArgumentParser();m=p.add_mutually_exclusive_group(required=True);m.add_argument('--pack',type=Path);m.add_argument('--build',action='store_true');m.add_argument('--sheet',action='store_true');m.add_argument('--unpack',type=Path);p.add_argument('--out',type=Path);args=p.parse_args()
    if args.pack:pack(args.pack)
    elif args.build:build()
    elif args.sheet:sheet()
    else:need(args.out is not None,'no destination');unpack(args.unpack,args.out)
