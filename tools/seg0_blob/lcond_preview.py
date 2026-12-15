"""交付先標記再產圖的兩張圖與真正的圖片–label 配對。只驗收、製圖；永不訓練或上傳。"""
import argparse,base64,hashlib,io,json,os,struct,sys,zipfile
from pathlib import Path

NAMES={'primary':'先標記再產圖_來源與成品.png','ab':'判別器回饋_同片對照.png','pairs':'生成圖與原始標記_待審.zip'}

def need(x,t):
    if not x:raise ValueError(t)
def sha(x):return hashlib.sha256(x).hexdigest()
def enc(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
def load(p):return json.loads(p.read_bytes())
def keep(p,b):
    if p.exists():need(p.read_bytes()==b,'existing file differs: '+p.name)
    else:
        with p.open('xb') as f:f.write(b)
    need(p.read_bytes()==b,'file readback differs')

def render(tag):
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    R=Path(sys.executable).parents[2];rel=R/'code_releases'/tag;need(tag=='lcond-'+sha((rel/'bundle.json').read_bytes())[:12],'bad release');sys.path.insert(0,str(rel));import lcond_inputs as inp;from lcond_labels import verify
    A=inp.AREA;audit=load(A/'paired_audit.json');result=load(A/'result.json');need(audit['approval']=='pending' and result['same_schedule'] and not result['approved'] and load(A/'state.json')['status']=='verified','no verified paired comparison');rows,_=verify(R);by={r['id']:r for r in rows}; plan,frozen=inp.requests(rows);bank=inp.Images();prelabels=[q['prelabel'] for q in plan]; images={};records={}
    for arm in ('control','feedback'):
        d=A/arm;h=result['arms'][arm];need(sha((d/'image_labels.jsonl').read_bytes())==h['image_labels.jsonl']==audit['arms'][arm]['labels_sha256'] and sha((d/'images.npy').read_bytes())==h['images.npy']==audit['arms'][arm]['paired_images_sha256'],'image/label file changed');images[arm]=np.load(d/'images.npy',allow_pickle=False); records[arm]=[json.loads(s) for s in (d/'image_labels.jsonl').read_bytes().splitlines()];need([v['prelabel'] for v in records[arm]]==prelabels,'file not paired with frozen labels')
    pick=[]
    def bykind(role,lab,t,src):return next(i for i,q in enumerate(plan) if q['role']==role and (q['prelabel']['label'],q['prelabel']['subtype'],q['prelabel']['source'])==(lab,t,src))
    for role,t in [('core','ring'),('core','one_side'),('detail','two_sides'),('detail','broken_ring'),('detail','unknown')]:pick.append(bykind(role,'hotspot',t,'official' if t=='unknown' else 'synthetic'))
    for role,t in [('core','shadow_only'),('core','streak'),('core','glare'),('detail','bright_region'),('detail','unknown')]:pick.append(bykind(role,'solar_panel',t,'official' if t=='unknown' else 'synthetic'))
    orig=[bank.pixels(by[prelabels[i]['id']],plan[i]['source_view']) for i in pick];need(len(set(pick))==10 and all(q['role']!='staged_train' for q in (plan[i] for i in pick)),'preview taken from fitting split')
    # 調色、灰階與每個像素的大小固定。兩張都只分上下兩區。
    fonts=Path(os.environ['WINDIR'])/'Fonts';norm=next((fonts/n for n in ('msjh.ttc','msyh.ttc') if (fonts/n).exists()),None);bold=next((fonts/n for n in ('msjhbd.ttc','msyhbd.ttc') if (fonts/n).exists()),norm);need(norm is not None,'no Chinese font')
    labels=['環形暗框','單側陰影','兩側陰影','亮區斷續框','實拍：官標熱點','只有陰影','短條干擾','圓團干擾','大片亮區','實拍：官標正常'];W,H=934,1502; blobs={}
    for key in ('primary','ab'):
        page=Image.new('RGB',(W,H),'white');dr=ImageDraw.Draw(page);boxes=[]
        def txt(x,y,text,sz,b=False,color='#233138'):
            f=ImageFont.truetype(str(bold if b else norm),sz);need(dr.textbbox((x,y),text,font=f)[2]<=W-10,'caption overflow');dr.text((x,y),text,fill=color,font=f)
        def panel(y,title,note,data,col):
            dr.rectangle((0,y,W,y+6),fill=col);txt(25,y+16,title,30,True,col);txt(25,y+65,note,20)
            for row,lab in [(0,'先定標記：熱點'),(1,'先定標記：正常（可以有亮斑）')]:
                yy=y+104+row*306;txt(25,yy-7,lab,22,True)
                for j in range(5):
                    ii=5*row+j;x=25+j*182;top=yy+23;im=data[ii];tile=Image.fromarray(im).resize((160,256),Image.Resampling.NEAREST).convert('RGB');page.paste(tile,(x,top));boxes.append((x,top,im));txt(x,top+257,labels[ii],17)
        if key=='primary':panel(0,'上區｜先標好的來源影像','每列前四張是已知畫法的合成輸入；最右欄是有官方標記的訓練實拍。',orig,'#285367')
        else:panel(0,'上區｜不把「圖和標記是否相配」的意見回傳','兩臂都使用同一張來源、同一份標記與外觀判別；比較的只是語義意見是否回傳。',[images['control'][i] for i in pick],'#425665')
        panel(749,'下區｜有標記回饋的產圖結果','同一欄、同一位置、同一原標記；實拍沒有外觀細標就保留未知，不由模型補。',[images['feedback'][i] for i in pick],'#854021')
        buf=io.BytesIO();page.save(buf,format='PNG');raw=buf.getvalue()
        with Image.open(io.BytesIO(raw)) as check:
            for x,y,im in boxes:need(np.array_equal(np.asarray(check.crop((x,y,x+160,y+256)).convert('L')),np.repeat(np.repeat(im,2,0),2,1)),'sheet pixels/source mismatch')
        blobs[key]=raw
    # ZIP 內每張 PNG 可單獨用，與表內相同索引相連。預覽／待審來源分列；絕不是官方 submission.json。
    zipbuf=io.BytesIO(); metadata=[]
    def member(z,name,b):
        info=zipfile.ZipInfo(name,date_time=(2026,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;z.writestr(info,b)
    with zipfile.ZipFile(zipbuf,'w') as z:
        for i,(q,v,im) in enumerate(zip(plan,records['feedback'],images['feedback'],strict=True)):
            row=by[q['prelabel']['id']];need(v['prelabel']==inp.rowlabel(row) and sha(inp.enc(v['prelabel']))==q['label_hash'] and v['image_index']==i and v['image_sha256']==sha(im.tobytes()) and not v['downstream_released'],'refuse to relabel/enable training');s=io.BytesIO();Image.fromarray(im).save(s,format='PNG');name=f'images/{i:04d}.png';member(z,name,s.getvalue());metadata.append({'image':name,'source_id':row['id'],'label':row['label'],'visual_subtype':None if row['subtype']=='unknown' else row['subtype'],'subtype_source':row['subtype_source'],'official_source_reason':row['reason'],'label_source':row['source'],'frozen_label_sha256':q['label_hash'],'source_view':q['source_view'],'source_pixels_sha256':q['source_pixel_sha256'],'generated_pixels_sha256':v['image_sha256'],'role':q['role'],'source_split':row['split'],'review_approved':False,'downstream_released':False})
        member(z,'labels.jsonl',b''.join(enc(x)+b'\n' for x in metadata));member(z,'README.txt',('待目視，不是提交檔，也不是已批准訓練集。每列 image 是生成成品，label 是產圖前鎖定的原類別，外觀細類沒有依據就是 null。official_source_reason 隨來源保留，並非由生成圖重新診斷。core/detail 只供目視與驗收，不能進分類器訓練。staged_train 在核准之前也不放行。\nshade types: one_side / two_sides / broken_ring = 單側陰影／雙側陰影／斷續黑框。').encode())
    blobs['pairs']=zipbuf.getvalue()
    with zipfile.ZipFile(io.BytesIO(blobs['pairs'])) as z:
        meta=[json.loads(v) for v in z.read('labels.jsonl').splitlines()];need(len(meta)==len(plan) and len(z.infolist())==len(plan)+2,'incomplete zip')
        for m,q in zip(meta,plan,strict=True):
            with Image.open(io.BytesIO(z.read(m['image']))) as im:need(sha(np.asarray(im).tobytes())==m['generated_pixels_sha256'] and m['label']==q['prelabel']['label'] and m['frozen_label_sha256']==q['label_hash'],'zip image/annotation mismatch')
    archive=A/'delivered';archive.mkdir(exist_ok=True); files={}
    for k,b in blobs.items():keep(archive/NAMES[k],b);files[k]={'sha256':sha(b),'data':base64.b64encode(b).decode('ascii')}
    print(json.dumps({'files':files,'roles':frozen['roles'],'n':len(plan),'panel_source_ids':[prelabels[i]['id'] for i in pick],'ledger':frozen['ledger_sha256'],'requests':frozen['requests_sha256']}))

def unpack(src,dst):
    r=load(src);need(set(r['files'])==set(NAMES) and len(r['panel_source_ids'])==10 and r['n']==sum(r['roles'].values()),'bad package');dst.mkdir(parents=True,exist_ok=True)
    for k,v in r['files'].items():
        b=base64.b64decode(v['data'],validate=True);need(sha(b)==v['sha256'],'bad payload')
        if k!='pairs':need(b[:8]==b'\x89PNG\r\n\x1a\n' and struct.unpack('>II',b[16:24])==(934,1502),'wrong sheet')
        else:
            with zipfile.ZipFile(io.BytesIO(b)) as z:need(len(z.namelist())==r['n']+2 and z.testzip() is None,'bad zip transfer')
        keep(dst/NAMES[k],b);print(NAMES[k],v['sha256'])
    print(json.dumps({k:v for k,v in r.items() if k!='files'}))
if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--render',action='store_true');g.add_argument('--unpack',type=Path);p.add_argument('--release');p.add_argument('--directory',type=Path);a=p.parse_args();render(a.release) if a.render else unpack(a.unpack,a.directory)
