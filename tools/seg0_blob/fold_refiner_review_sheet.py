"""G04 成品目視：兩區照片，不做模型推論、不改任何標記。不靠肉眼或本次輸出分數選例。
本機：--pack <新遠端腳本> --reference <前次 g1 預覽的 sheet_g1.npz>（只嵌實拍像素摘要，不帶照片）。
資料主機：用 --render 執行該腳本，stdout 為 PNG 傳輸封套。本機：--unpack <封套> --out <PNG>。
"""
import argparse
import ast
import base64
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import zipfile

REFS = None  # 封裝時置入舊預覽的實拍摘要
RESULT_SHA='78f80faeea389f3dc6f2910caff1127cdde4810a8f283128ae8bf9b9bca17dd2'
SAMPLE_SHA='acb13f728f62d92ad2a75cc325f23c3097cafda58e1d84596b0ddd87bd3a80d6'
INPUT_SHA='68616523562fdabf6344c52cf7850d2bd4d0781232ef8bfb0bf27abdadfd052c'
BUNDLE='7c0986985dace30aa667dd02ef6e47e6036503ba0e2e23904f01dca978b1d253'


def sha(b): return hashlib.sha256(b).hexdigest()
def need(ok,msg):
    if not ok: raise ValueError(msg)
def load(p): return json.loads(p.read_bytes())
def manifest(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))


def npy_v1(data,shape,descr):
    need(data[:8]==b'\x93NUMPY\x01\x00','unsupported NPY header'); n=int.from_bytes(data[8:10],'little'); h=ast.literal_eval(data[10:10+n].decode('latin1').strip())
    need(h['shape']==shape and h['descr']==descr and not h['fortran_order'],'unexpected cached reference layout'); return data[10+n:]


def pack(ref,dest):
    with zipfile.ZipFile(ref) as z:
        need(z.getinfo('real.npy').file_size<400000 and z.getinfo('real_kind.npy').file_size<2048,'unexpected cached reference size')
        raw=npy_v1(z.read('real.npy'),(36,128,80),'|u1'); labs=npy_v1(z.read('real_kind.npy'),(36,),'<U2')
    need(len(raw)==36*128*80 and len(labs)==36*8,'truncated cache')
    kinds=[labs[i:i+8].decode('utf-32-le').rstrip('\0') for i in range(0,len(labs),8)]; need(kinds==['一般']*18+['旗標']*18,'wrong reference rows')
    refs=[(k,sha(raw[i*128*80:(i+1)*128*80])) for i,k in enumerate(kinds)]; need(len({x[1] for x in refs})==36,'duplicate cached image')
    src=Path(__file__).read_text(encoding='utf-8'); mark='REFS = None  # 封裝時置入舊預覽的實拍摘要\n'; need(src.count(mark)==1,'ambiguous marker')
    with dest.open('x',encoding='utf-8') as f: f.write(src.replace(mark,'REFS = '+repr(refs)+'\n'))


def synthetic_examples(root,samples):
    import numpy as np
    d=root/'runs/synth_keep/aicup_synth/merged2f_s61'; p=root/'runs/research_20261202/paired_source_folds_G01_G02_G03_G04_v1.json'; doc=load(p)
    need(sha(p.read_bytes())==INPUT_SHA and sha((d/'manifest_IR.csv').read_bytes())==doc['manifests_sha256'][d.name],'wrong sources')
    rows=manifest(d/'manifest_IR.csv'); ids=np.asarray(doc['folds']['G04']['train_idx']); rr=[rows[i] for i in ids]
    syn=np.array([r['group']=='EXT' for r in rr]); hot=np.array([r['label']=='hotspot' for r in rr]); rs=np.random.default_rng(7)
    ev=np.concatenate([rs.choice(np.flatnonzero(~syn),3000,replace=False),rs.choice(np.flatnonzero(syn),1000,replace=False)])
    r3=np.random.default_rng(3); loc=np.concatenate([r3.choice(np.flatnonzero(mask),n,replace=False) for mask,n in ((syn[ev]&hot[ev],12),(syn[ev]&~hot[ev],6),(~syn[ev],6))]); original=ids[ev[loc]]
    source=np.load(d/'crops_IR.npy',mmap_mode='r',allow_pickle=False); before=samples['before']; after=samples['after']; kinds=samples['kind'].tolist()
    need(kinds==['hot']*12+['neg']*6+['realtrain']*6 and np.array_equal(source[original,0],before),'saved image membership/order mismatch'); need(np.array_equal(before[before<=8],after[before<=8]),'black guard failed')
    images=[]; selected=[]; used_frames=set()
    for kind,label in [('hot','hotspot'),('neg','solar_panel')]:
        candidates=[(i,rows[ix]['key']) for i,ix in enumerate(original) if kinds[i]==kind]; used_styles=set(); group=[]
        for distinct_style in (True,False):
            for i,key in candidates:
                prefix,frame,obj,style=key.split('/'); need(prefix=='synth' and rows[original[i]]['label']==label,'wrong synthetic label')
                if len(group)==4: break
                if frame in used_frames or (distinct_style and style in used_styles): continue
                group.append(i); used_frames.add(frame); used_styles.add(style); selected.append({'sample':i,'family':style,'source_index':int(original[i]),'pixel_sha256':sha(after[i].tobytes())})
        need(len(group)==4,'not enough distinct synthetic backgrounds'); images.extend(after[i] for i in group)
    return images,selected


def actual_examples(root):
    import numpy as np
    rel=root/'code_releases/fold208-7c0986985dac'; te=root/'runs/submit/v5c/crops_ir'; seg=set(load(rel/'seg0_frames.json'))
    rr=[r for r in manifest(te/'manifest_IR.csv') if Path(r['key']).stem in seg]; frames=sorted({Path(r['key']).stem for r in rr}); hold=set(np.random.default_rng(12345).choice(frames,max(1,len(frames)//5),replace=False).tolist()); h=[r for r in rr if Path(r['key']).stem in hold]; need(len(h)==2835,'wrong held-out target pool')
    wanted={v for _,v in REFS}; matched=defaultdict(list); arr=np.load(te/'crops_IR.npy',mmap_mode='r',allow_pickle=False)
    for r in h:
        im=np.asarray(arr[int(r['idx']),0]); d=sha(im.tobytes());
        if d in wanted: matched[d].append((Path(r['key']).stem,im))
    chosen=[]; origins=[]; seen=set()
    for k in ('旗標','一般'):
        group=[]
        for label,d in REFS:
            if label!=k or len(matched[d])!=1: continue
            fr,im=matched[d][0]
            if fr in seen: continue
            group.append(im); seen.add(fr); origins.append(d)
            if len(group)==4: break
        need(len(group)==4,'unable to verify four distinct reference frames per group'); chosen.extend(group)
    return chosen,origins


def render():
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    need(REFS is not None,'pack the exact reference first'); root=Path(sys.executable).parents[2]; job=root/'runs/research_20261202/g04_refit_7c0986985dac'; out=root/'runs/synth_keep/aicup_synth/gan2f_source_folds/G04/g1'
    p=job/'result.json'; r=load(p); need(sha(p.read_bytes())==RESULT_SHA and r['bundle_sha256']==BUNDLE and r['fold']=='G04' and r['child_rc']==0 and r['full_steps']==30000 and load(job/'state.json')['status']=='verified','wrong/incomplete run')
    sample=out/'samples.npz'; need(sha(sample.read_bytes())==SAMPLE_SHA==r['output_hashes']['samples.npz'],'sample file mismatch')
    with np.load(sample,allow_pickle=False) as z: generated,keys=synthetic_examples(root,z)
    real,origins=actual_examples(root)
    fonts=Path(os.environ['WINDIR'])/'Fonts'; regular=next((fonts/n for n in ('msjh.ttc','msyh.ttc') if (fonts/n).is_file()),None); bold=next((fonts/n for n in ('msjhbd.ttc','msyhbd.ttc') if (fonts/n).is_file()),regular); need(regular is not None,'Chinese font missing')
    fw=lambda n,b=False:ImageFont.truetype(str(bold if b else regular),n)
    W=742; cw,ch=160,256; margin=27; gap=16; H=1490
    page=Image.new('RGB',(W,H),'#ffffff'); dr=ImageDraw.Draw(page); boxes=[]
    def text(x,y,t,size,ink='#1c2428',heavy=False):
        font=fw(size,heavy); need(dr.textbbox((x,y),t,font=font)[2]<=W-12,'caption too wide'); dr.text((x,y),t,fill=ink,font=font)
    def section(y,title,note,row1,row2,ims,color):
        dr.rectangle((0,y,W,y+7),fill=color); text(margin,y+17,title,32,color,True); text(margin,y+68,note,20)
        for row,lab in enumerate((row1,row2)):
            yy=y+111+row*298; text(margin,yy-9,lab,22,'#23323b',True)
            for k in range(4):
                im=ims[4*row+k]; xx=margin+k*(cw+gap); top=yy+26
                tile=Image.fromarray(im).resize((cw,ch),Image.Resampling.NEAREST).convert('RGB'); page.paste(tile,(xx,top)); boxes.append((xx,top,im))
    section(0,'上區｜段 0 實拍參考','沿用前次預覽的實拍；這些照片沒有官方逐片答案。','前次預覽的熱點候選組','前次預覽的一般組',real,'#24556a')
    section(733,'下區｜這次產圖器的最終輸出','以下按輸入的訓練標記分組，與上區不是同一片板。','熱點訓練例　① 至 ④','正常訓練例　⑤ 至 ⑧（也可以有亮斑）',generated,'#854021')
    text(margin,1450,'每列由左到右；所有影像使用相同灰階與放大倍率。',19,'#404b50')
    buf=io.BytesIO(); page.save(buf,format='PNG'); raw=buf.getvalue()
    with Image.open(io.BytesIO(raw)) as saved:
        for x,y,im in boxes:
            a=np.asarray(saved.crop((x,y,x+cw,y+ch))); expanded=np.repeat(np.repeat(im,2,axis=0),2,axis=1)
            need(a.shape==(ch,cw,3) and all(np.array_equal(a[:,:,k],expanded) for k in range(3)),'delivered pixels differ from intended source')
    print(json.dumps({'sha256':sha(raw),'size':[W,H],'samples_sha256':SAMPLE_SHA,'rendered_tiles':len(boxes),'reference_pixel_hashes':origins,'source_tiles':keys,'png':base64.b64encode(raw).decode('ascii')},ensure_ascii=True))


def unpack(src,dest):
    r=load(src); raw=base64.b64decode(r['png'],validate=True); need(sha(raw)==r['sha256'] and raw[:8]==b'\x89PNG\r\n\x1a\n' and list(struct.unpack('>II',raw[16:24]))==r['size'] and r['samples_sha256']==SAMPLE_SHA and r['rendered_tiles']==16,'bad PNG transfer')
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists(): need(dest.read_bytes()==raw,'existing destination differs; refusing overwrite')
    else:
        with dest.open('xb') as f:f.write(raw)
    need(sha(dest.read_bytes())==r['sha256'],'local file readback failed'); print(json.dumps({k:v for k,v in r.items() if k not in ('png','reference_pixel_hashes','source_tiles')}|{'families':[v['family'] for v in r['source_tiles']]},ensure_ascii=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); g=ap.add_mutually_exclusive_group(required=True); g.add_argument('--pack',type=Path); g.add_argument('--render',action='store_true'); g.add_argument('--unpack',type=Path); ap.add_argument('--reference',type=Path); ap.add_argument('--out',type=Path); a=ap.parse_args()
    if a.pack: need(a.reference is not None,'reference required'); pack(a.reference,a.pack)
    elif a.unpack: need(a.out is not None,'destination required'); unpack(a.unpack,a.out)
    else: render()
