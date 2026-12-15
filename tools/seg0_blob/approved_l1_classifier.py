"""只組核准的 224 張及其同源對照；不更新原圖包、不推論測試集。"""
import csv
import hashlib
import io
import json
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(sys.executable).parents[2]
STORE = ROOT/'runs/research_20261202'
AREA = STORE/'solar_hotspot_L1_224_v1'
TRAINER = ROOT/'code_releases/hardneg-fb291de'
GEN = ROOT/'code_releases/lcond-a15a196ad0b3'
BATCH = STORE/'labelled_gan_L1'
ZIP_NAME = '生成圖與原始標記_待審.zip'
ZIP_SHA = 'd7df9daa868582d35b38e743063e4f16dee3325df6cf72aae9fc3e186b8ce937'
SUBSET_SHA = '6c4f5a3d588c02c685626be40ec3912312766d603bb24b482f23a85851af94b5'
LEDGER_SHA = 'cf536d19f9ad8ad5ccc8ebdcf3c763b0d03f408d43c040d70cdb1360fe280dd4'
AUDIT_SHA = 'c411a45f0b16705d34fbe0775bde476fd01e2705aa937549f05dbc64b40deea3'
REQUESTS_SHA = '8cdc3dd063a683642375b94f77bbfa181490525db4ce1762863f336f1052ccc8'
TRAIN_SHA = 'e0f5edf7b870c777621ab8a60cc33c9f85665c6a8a7d7630b1cc726212548e4c'
WMI_SHA = '452eef38a3e920de4e7ede39816f7cddad4a00a4d654c4cb3008c15769939eb8'
ARMS = ('source', 'approved')
VIEWS = ('native', 's61')


def need(ok, message):
    if not ok:
        raise ValueError(message)


def enc(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def hashfile(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def sha(v):
    return hashlib.sha256(v).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def excl(p, v):
    with p.open('xb') as f:
        f.write(enc(v))


def selected(plan, metadata):
    """拒絕等量換成員、角色越界、改主類及錯置 PNG；回傳原圖包中的索引。"""
    use, ids = [], set()
    need(plan and len(plan) == len(metadata), 'empty or uneven release')
    for i, (q, m) in enumerate(zip(plan, metadata, strict=True)):
        s = q['prelabel']; k = s['id']; role = q['role']
        expected = {'source_id': k, 'label': s['label'], 'source_split': s['split'], 'role': role,
                    'source_view': q['source_view'], 'source_pixels_sha256': q['source_pixel_sha256'],
                    'frozen_label_sha256': q['label_hash'], 'image': f'images/{i:04d}.png'}
        need(q['seq'] == i and k not in ids and all(m.get(a) == b for a,b in expected.items()), 'reordered or relabelled source')
        ids.add(k)
        if role == 'staged_train':
            need(s['split'] == 'train', 'review/held-out source in training'); use.append(i)
        else:
            need(role in ('core', 'detail') and s['split'] in ('dev','review','quarantine'), 'unknown or misplaced review role')
    need(use, 'no approved training images')
    return use


def trainer_files():
    files={'src/spkit/train_cls.py':TRAIN_SHA, 'src/spkit/data/splits.py':'0ac5866c8906f685be478348fa0980aad53fd1f42762b07b5c1a841170ea7e01',
           'src/spkit/text/reason_rules.py':'13ba63dbaebda65cb0bd55c62d4392a81610ade21bac90c2411e8d1c07ffd617',
           'driver_arm2fgan.py':'71d8181d58e104bd7dbd11c3663449137921c1e679c769b87abf7ab192823cb3'}
    for name,dg in files.items():
        need(hashfile(TRAINER/name) == dg, 'trainer lineage mismatch: '+name)
    return files


def prepare():
    import numpy as np
    from PIL import Image
    need(not AREA.exists() and ROOT.drive.upper() != 'C:' and shutil.disk_usage(ROOT).free > 4*2**30, 'existing trial or insufficient data-disk space')
    files=trainer_files()
    need(sha((GEN/'bundle.json').read_bytes()) == 'a15a196ad0b3f6b85cbc6f8f08c3f379b277fe98fed2f6f2acf889644dbfc20d','generator release mismatch')
    for name,dg in read(GEN/'bundle.json').items(): need(hashfile(GEN/name)==dg,'release member changed: '+name)
    sys.path.insert(0,str(GEN)); sys.path.insert(0,str(TRAINER/'src'))
    import lcond_inputs as inp
    from lcond_labels import verify
    from spkit.text.reason_rules import reason_category
    from spkit.train_cls import split_rows, CropDS
    rows,receipt=verify(ROOT); by={r['id']:r for r in rows}; plan,freeze=inp.requests(rows)
    need(receipt['records_sha256']==freeze['ledger_sha256']==LEDGER_SHA and freeze['requests_sha256']==REQUESTS_SHA and hashfile(BATCH/'paired_audit.json')==AUDIT_SHA,'unrecognised source batch')
    aud=read(BATCH/'paired_audit.json')['arms']['feedback']; old=BATCH/'feedback'; zp=BATCH/'delivered'/ZIP_NAME
    need(hashfile(zp)==ZIP_SHA and hashfile(old/'images.npy')==aud['paired_images_sha256'] and hashfile(old/'image_labels.jsonl')==aud['labels_sha256'],'not the delivered feedback arm')
    saved=np.load(old/'images.npy',mmap_mode='r',allow_pickle=False); original=[json.loads(l) for l in (old/'image_labels.jsonl').read_bytes().splitlines()];genpix={}
    with zipfile.ZipFile(zp) as z:
        meta=[json.loads(l) for l in z.read('labels.jsonl').splitlines()]; use=selected(plan,meta)
        need(len(z.infolist())==len(set(z.namelist()))==242 and len(original)==len(plan)==len(saved)==240 and len(use)==224,'wrong archive size or role')
        for i,(q,m) in enumerate(zip(plan,meta,strict=True)):
            r=by[m['source_id']];v=original[i]
            need(q['prelabel']==inp.rowlabel(r)==v['prelabel'] and m['official_source_reason']==r['reason'] and m['visual_subtype']==(None if r['subtype']=='unknown' else r['subtype']) and v['image_index']==i,'original annotation mismatch')
            with Image.open(io.BytesIO(z.read(m['image']))) as im:
                img=np.asarray(im).copy()
            need(img.shape==(128,80) and img.dtype==np.uint8 and sha(img.tobytes())==m['generated_pixels_sha256']==v['image_sha256'] and np.array_equal(img,saved[i]),'approved PNG not from feedback output')
            if i in use: genpix[r['id']]=img
    release_cols=('source_id','label','frozen_label_sha256','source_view','source_pixels_sha256','generated_pixels_sha256')
    signature=sha(enc([[meta[i][c] for c in release_cols] for i in use]));need(signature==SUBSET_SHA,'released membership or image has changed')
    review_comp={p['prelabel']['component'] for p in plan if p['role']!='staged_train'}
    official=[r for r in rows if r['source']=='official'];base=[r for r in official if r['split']=='train']; extra=[by[meta[i]['source_id']] for i in use]
    ev=[r for r in official if r['split']=='hold_g04' or (r['split']=='dev' and r['component'] not in review_comp)]
    for field in ('component','frame','track'):
        train_vals={r[field] for r in base+extra if r[field] is not None}; val_vals={r[field] for r in ev if r[field] is not None};need(not train_vals&val_vals,'leaked '+field)
    need(not {r['component'] for r in base+extra}&review_comp and all(r['group']!='G04' and r['split']=='train' for r in base+extra) and all((r['group']=='G04')==(r['split']=='hold_g04') for r in ev),'review or G04 in training')
    banned={m['generated_pixels_sha256'] for m in meta if m['role']!='staged_train'} | {r[v+'_sha256'] for r in ev for v in VIEWS}
    need(not banned & ({sha(p.tobytes()) for p in genpix.values()} | {r[v+'_sha256'] for r in base+extra for v in VIEWS}), 'exact held-out or review image repeated in training')
    need(len(base)==20383 and len(extra)==224 and sum(r['label']=='hotspot' and r['group']=='G04' for r in ev)==216,'changed training/evaluation population')
    banks,tables={},{}
    for store,stem in [('base','merged2f'),('extra','merged2bii')]:
        for view in VIEWS:
            stemdir=inp.BASE/(stem+'_'+view);banks[store,view]=np.load(stemdir/'crops_IR.npy',mmap_mode='r',allow_pickle=False)
            with (stemdir/'manifest_IR.csv').open(encoding='utf-8-sig',newline='') as f: tables[store,view]=list(csv.DictReader(f))
    view_by_id={meta[i]['source_id']:meta[i]['source_view'] for i in use};outrows=[]; split={};fit=len(base)+len(extra)
    jobs=[('official',r,None) for r in base]+[('pair',r,view_by_id[r['id']]) for r in extra]+[('exam',r,v) for v in VIEWS for r in ev]
    AREA.mkdir(exist_ok=False);excl(AREA/'visual-release.json',{'decision':'目視通過','arm':'feedback','archive_sha256':ZIP_SHA,'original_source_ledger_sha256':LEDGER_SHA,'allowed_role':'staged_train','selected_sha256':signature,'allowed_count':224,'never_train_roles':['core','detail'],'upload':False})
    catalog={};buf={};man={}
    for arm in ARMS:
        for view in VIEWS:
            d=AREA/f'{arm}_{view}';d.mkdir();buf[arm,view]=np.lib.format.open_memmap(d/'crops_IR.npy',mode='w+',dtype='u1',shape=(len(jobs),2,128,80))
    for n,(role,r,fixed_view) in enumerate(jobs):
        rid=r['id'];part=int(role=='exam');need(split.setdefault(r['frame'],part)==part,'a frame crosses folds'); desc={'role':role,'id':rid,'view':fixed_view,'label':r['label'],'frame':r['frame'],'group':r['group'],'split':r['split'],'component':r['component'],'track':r['track'],'rel_p95':r['rel_p95']}; outrows.append(desc)
        for view in VIEWS:
            src=fixed_view or view; loc=(r['store'],src); row=dict(tables[loc][r['idx']]);x=np.asarray(banks[loc][r['idx']]);need(row['key']==r['key'] and row['label']==r['label'] and sha(x[0].tobytes())==r[src+'_sha256'],'raw source changed: '+rid)
            # 只有官方成因才能教成因頭；四項來源特徵均維持該列所對應的成像讀值。
            cat=reason_category(r['label'],r['reason']) if r['source']=='official' and r['label']=='hotspot' else ''
            if r['source']=='official':need(row['cat']==cat,'official reason/category mismatch')
            row.update(idx=str(n),key=f'{role}/{fixed_view or "either"}/{rid}',frame=r['frame'],group=r['group'],cat=cat);row.pop('w',None);man.setdefault(view,[]).append(row)
            for arm in ARMS:buf[arm,view][n]=x
            if role=='pair':buf['approved',view][n,0]=genpix[rid]
    for b in buf.values():b.flush()
    del buf,b
    for arm in ARMS:
        for view in VIEWS:
            folder=AREA/f'{arm}_{view}';table=man[view]
            with (folder/'manifest_IR.csv').open('x',encoding='utf-8',newline='') as f:
                wr=csv.DictWriter(f,list(table[0]));wr.writeheader();wr.writerows(table)
            catalog[folder.name]={k:hashfile(folder/k) for k in ('crops_IR.npy','manifest_IR.csv')}
    excl(AREA/'split.json',split);excl(AREA/'rows.json',outrows); groups=ROOT/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'
    tr,va=split_rows(man['native'],str(groups),'1','json',False,str(AREA/'split.json'));need([int(s['idx']) for s in tr]==list(range(fit)) and [int(s['idx']) for s in va]==list(range(fit,len(jobs))),'actual trainer split differs')
    # 從正式 Dataset 重讀全部 224 的兩種分支；實拍／考題的兩臂則按區塊作實際像素逐位元比對。
    pairs={}
    for view in VIEWS:
        x0=np.load(AREA/f'source_{view}/crops_IR.npy',mmap_mode='r');x1=np.load(AREA/f'approved_{view}/crops_IR.npy',mmap_mode='r');need(np.array_equal(x0[:len(base)],x1[:len(base)]) and np.array_equal(x0[fit:],x1[fit:]) and np.array_equal(x0[:,1],x1[:,1]),'unapproved difference outside treatment')
        for arm in ARMS:
            ds=CropDS(str(AREA/f'{arm}_{view}/crops_IR.npy'),man[view], 'IR',False,no_context=True)
            for j,i in enumerate(use,len(base)):
                xx,ff,yy,cc=ds[j]; m=meta[i]; fv=man[view][j]; expected=m['generated_pixels_sha256' if arm=='approved' else 'source_pixels_sha256']; need(xx.shape==(1,128,80) and sha((xx[0]*255).round().byte().numpy().tobytes())==expected and yy==int(m['label']=='hotspot') and np.allclose(ff.numpy(),[float(fv[k])/50 for k in ('rel_mean','rel_p95','intra_max')]+[float(fv['eo_crack_count'])]) and (cc<0 or m['label_source']=='official'),'trainer received wrong tensor, feature or label');pairs.setdefault(str(j),{})[arm]=expected
    need(all(v['source']!=v['approved'] for v in pairs.values()),'unchanged released training pair')
    # 實測資源小組：輸入格式和正式訓練一樣，有正負、成因與 256 張驗證；不拿來估分類表現。
    pr=[j for j in range(len(base)) if outrows[j]['label']=='hotspot'][:64]+[j for j in range(len(base)) if outrows[j]['label']=='solar_panel'][:96]+list(range(len(base),fit))+list(range(fit,fit+256));need(len(pr)==640,'bad probe population')
    for view in VIEWS:
        d=AREA/('probe_'+view);d.mkdir();source=AREA/f'approved_{view}';np.save(d/'crops_IR.npy',np.asarray(np.load(source/'crops_IR.npy',mmap_mode='r')[pr]),allow_pickle=False)
        with (d/'manifest_IR.csv').open('x',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,list(man[view][0]));w.writeheader();w.writerows(dict(man[view][oldidx],idx=str(j)) for j,oldidx in enumerate(pr))
        catalog[d.name]={k:hashfile(d/k) for k in ('crops_IR.npy','manifest_IR.csv')}
    excl(AREA/'pair-inputs.json',pairs);h={k:hashfile(AREA/k) for k in ('split.json','rows.json','pair-inputs.json','visual-release.json')}
    rep={'fit':fit,'common_official':len(base),'released_pairs':len(extra),'review_used':0,'held_observations':len(ev),'g04_hot_tracks':len({r['track'] for r in ev if r['group']=='G04' and r['label']=='hotspot'}),'catalog':catalog,'files':h,'trainer_files':files,'approval_sha256':signature,'zip_sha256':ZIP_SHA,'held_views':list(VIEWS)};excl(AREA/'prepared.json',rep);print(json.dumps({k:v for k,v in rep.items() if k not in ('catalog','files','trainer_files')}))


if __name__=='__main__':
    need(sys.argv[1:]==['--prepare'],'expected --prepare'); prepare()
