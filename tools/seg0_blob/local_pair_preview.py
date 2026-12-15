"""局部成對產圖試作的目視交付。讀舊版『只作顯示比較』；本程式不含訓練與權重更新。
在資料主機用 --render；本機 --unpack <傳輸封套> --directory <目錄>。同一組 8 張、同一倍率、同一灰階。
"""
import argparse,base64,hashlib,io,json,os,struct,sys
from pathlib import Path

OLD='19510ddb00b68df09d3f9572cd84d7cd3d31ac8da20813e5225d447a9c7679c9'
SELECTION='2cb81ed8ebf19ea277869eaa83eaa3aa48c0b99915d7a62f3da8d8e6dde50e3b'
OLD_SAMPLES='acb13f728f62d92ad2a75cc325f23c3097cafda58e1d84596b0ddd87bd3a80d6'
NAMES={'main':'局部成對試作_實拍與新版.png','compare':'局部成對試作_相同來源舊版與新版.png'}

def sha(x):return hashlib.sha256(x).hexdigest()
def need(x,m):
    if not x: raise ValueError(m)
def load(p):return json.loads(p.read_bytes())

def render():
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    R=Path(sys.executable).parents[2]; jobs=R/'runs/research_20261202'; oldjob=jobs/'g04_refit_7c0986985dac/review_v1'; job=jobs/'local_pair_R1b'; newdir=job/'candidate'; oldfile=R/'runs/synth_keep/aicup_synth/gan2f_source_folds/G04/g1/samples.npz'
    st=load(job/'state.json'); h=load(newdir/'DONE.json'); need(st['status']=='verified' and st['steps']==4096 and st['output_hashes']==h,'new result not verified')
    for k,v in h.items(): need(sha((newdir/k).read_bytes())==v,'new result changed')
    oldpng=(oldjob/'preview.png').read_bytes(); sele=(oldjob/'selection.json').read_bytes(); need(sha(oldpng)==OLD and sha(sele)==SELECTION and sha(oldfile.read_bytes())==OLD_SAMPLES,'old reference changed'); sel=json.loads(sele)['source_tiles']; ii=[v['sample'] for v in sel]
    with np.load(oldfile,allow_pickle=False) as p: old=p['after'][ii]; raw=p['before'][ii]
    with np.load(newdir/'review.npz',allow_pickle=False) as p:
        need(np.array_equal(raw,p['before']) and p['ids'].tolist()==[s['source_index'] for s in sel] and p['families'].tolist()==[s['family'] for s in sel],'not the same original subjects'); new=p['after']
    need(new.dtype==np.uint8 and new.shape==old.shape==(8,128,80) and np.array_equal(new[raw<=8],raw[raw<=8]),'changed black pixels or bad shapes')
    need(all(sha(im.tobytes())==s['pixel_sha256'] for im,s in zip(old,sel,strict=True)),'wrong previous version')
    fonts=Path(os.environ['WINDIR'])/'Fonts'; reg=next((fonts/n for n in ('msjh.ttc','msyh.ttc') if (fonts/n).is_file()),None); bold=next((fonts/n for n in ('msjhbd.ttc','msyhbd.ttc') if (fonts/n).is_file()),reg); need(reg is not None,'missing Chinese font'); W,H=742,1490; result={}
    reference=Image.open(io.BytesIO(oldpng)).convert('RGB'); need(reference.size==(W,H),'reference shape')
    for which in ('main','compare'):
        img=Image.new('RGB',(W,H),'white'); dr=ImageDraw.Draw(img); boxes=[]
        def text(x,y,t,n,b=False,col='#253238'):
            f=ImageFont.truetype(str(bold if b else reg),n); need(dr.textbbox((x,y),t,font=f)[2]<W-9,'text overflow'); dr.text((x,y),t,fill=col,font=f)
        def panel(y,title,desc,arr,color):
            dr.rectangle((0,y,W,y+7),fill=color);text(27,y+17,title,32,True,color);text(27,y+68,desc,20)
            for r,label in enumerate(('熱點訓練例　① 至 ④','正常訓練例　⑤ 至 ⑧（也可以有亮斑）')):
                yy=y+111+r*298;text(27,yy-9,label,22,True)
                for c in range(4):
                    x,top=27+c*176,yy+26; a=arr[4*r+c]; tile=Image.fromarray(a).resize((160,256),Image.Resampling.NEAREST).convert('RGB'); img.paste(tile,(x,top)); boxes.append((x,top,a))
        if which=='main':img.paste(reference.crop((0,0,W,733)),(0,0))
        else:panel(0,'上區｜已否決的舊版','只供同片比較；這些成品沒有用來訓練新版。',old,'#4d5a60')
        panel(733,'下區｜局部成對產圖・新試作','和上次相同的八個來源、相同順序，這版另行目視。',new,'#854021');text(27,1450,'每列由左到右；沒有逐張拉對比或改變亮度。',19)
        b=io.BytesIO();img.save(b,format='PNG'); data=b.getvalue()
        with Image.open(io.BytesIO(data)) as saved:
            if which=='main':need(np.array_equal(np.asarray(saved.crop((0,0,W,733))),np.asarray(reference.crop((0,0,W,733)))),'different real reference')
            for x,top,a in boxes:
                rgb=np.asarray(saved.crop((x,top,x+160,top+256))); want=np.repeat(np.repeat(a,2,0),2,1);need(all(np.array_equal(rgb[:,:,c],want) for c in range(3)),'wrong output pixels')
        result[which]={'sha256':sha(data),'png':base64.b64encode(data).decode('ascii')}
    meta={'source_ids':[v['source_index'] for v in sel],'review_hash':h['review.npz'],'pixel_delta_vs_old':np.abs(new.astype(float)-old.astype(float)).mean((1,2)).round(3).tolist()}
    arch=job/'preview_v1'; arch.mkdir(exist_ok=True)
    def keep(p,b):
        if p.exists():need(p.read_bytes()==b,'refusing to overwrite a different preview')
        else:
            with p.open('xb') as f:f.write(b)
    for k,v in result.items():keep(arch/(k+'.png'),base64.b64decode(v['png']))
    keep(arch/'selection.json',json.dumps(meta,sort_keys=True).encode()); print(json.dumps({'meta':meta,'files':result}))


def unpack(p,d):
    r=load(p); need(set(r['files'])==set(NAMES) and len(r['meta']['source_ids'])==8,'bad review manifest'); d.mkdir(parents=True,exist_ok=True)
    for k,v in r['files'].items():
        b=base64.b64decode(v['png'],validate=True); need(sha(b)==v['sha256'] and b[:8]==b'\x89PNG\r\n\x1a\n' and struct.unpack('>II',b[16:24])==(742,1490),'transfer changed'); dest=d/NAMES[k]
        if dest.exists():need(dest.read_bytes()==b,'existing file differs')
        else:
            with dest.open('xb') as f:f.write(b)
        need(sha(dest.read_bytes())==v['sha256'],'readback differs'); print(dest.name,v['sha256'])
    print(json.dumps(r['meta']))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); g=ap.add_mutually_exclusive_group(required=True);g.add_argument('--render',action='store_true');g.add_argument('--unpack',type=Path);ap.add_argument('--directory',type=Path);a=ap.parse_args()
    if a.render:render()
    else:need(a.directory is not None,'need destination');unpack(a.unpack,a.directory)
