from pathlib import Path
import hashlib,csv,json,sys
from collections import Counter
import numpy as np
R=Path(sys.executable).parents[2];S=R/'runs/research_20261202';D=S/'solar_source_scale_L1_v1';F=S/'solar_hotspot_L1_224_v1';src=R/'code_releases/hardneg-fb291de';sys.path.insert(0,str(src/'src'));import spkit.train_cls as cls
load=lambda p:json.loads(p.read_bytes());lines=lambda p:[json.loads(v) for v in p.read_bytes().splitlines()];h=lambda b:hashlib.sha256(b).hexdigest();C=load(D/'COMPLETE.json');assert not C['new_classifier_trained'] and not C['new_batch_approved'];assert all(h((D/k).read_bytes())==v for k,v in C['outputs'].items());assert h((D/'COMPLETE.json').read_bytes())=='4f3e7230ee8be351b6fe685fca6a05f974a401bce94ce9310b255aa6f7ebef8a';rs=lines(D/'training_index.jsonl');out=lines(D/'image_labels.jsonl');raw=lines(S/'lcond_labels_v1/records.jsonl');by={r['id']:r for r in raw};im=np.load(D/'images.npy',mmap_mode='r',allow_pickle=False);arr={};tables={};base=R/'runs/synth_keep/aicup_synth';
for store,stem in [('base','merged2f'),('extra','merged2bii')]:
 for view in ('native','s61'):
  dp=base/(stem+'_'+view);arr[store,view]=np.load(dp/'crops_IR.npy',mmap_mode='r',allow_pickle=False)
  with (dp/'manifest_IR.csv').open(encoding='utf-8-sig',newline='') as f:tables[store,view]=list(csv.DictReader(f))
classes=np.array([r['label']=='hotspot' for r in rs]);pairs=np.array([r['role']=='paired' for r in rs]);idnums={k:i for i,k in enumerate(sorted({r['id'] for r in rs}))};ids=np.array([idnums[r['id']] for r in rs]); stats={};checked=0
with np.load(D/'batch_indices.npz',allow_pickle=False) as z:
 for seed in range(3):
  a,b=z['small_seed'+str(seed)],z['full_seed'+str(seed)];assert a.shape==b.shape==(1920,128);assert np.array_equal(a[~pairs[a]],b[~pairs[b]])
  for typ,p,end in [('small',a,20383+224),('full',b,len(rs))]:
   assert np.array_equal(np.unique(p),np.arange(end)) and np.all(classes[p].sum(1)==64) and np.all((classes[p]&pairs[p]).sum(1)==32) and np.all((~classes[p]&pairs[p]).sum(1)==32);assert np.all(np.diff(np.sort(ids[p],axis=1),axis=1)>0);cnt=np.bincount(p.flatten(),minlength=len(rs));s=cnt[pairs&classes&(cnt>0)];stats[typ+str(seed)]=[int(s.min()),float(np.median(s)),int(s.max())]
  # 只用真實分類器的讀圖入口，不訓練、不開 GPU；看保留表的完整首批，兩種輸入分開查。
  for override in ('native','s61'):
   for arm in ('source','feedback'):
    mm=[];parts=[];checks=[]
    for j,k in enumerate(b[0]):
     t=rs[int(k)];r=by[t['id']];v=t.get('source_view',override);row=dict(tables[r['store'],v][r['idx']]);x=arr[r['store'],v][r['idx']].copy();chk=r[v+'_sha256'];assert h(x[0].tobytes())==chk and row['label']==r['label'];
     if arm=='feedback' and t['role']=='paired':
      ix=t['image_index'];q=out[ix];assert t['id']==q['prelabel']['id'] and r['label']==q['prelabel']['label'] and q['role']!='review_only';x[0]=im[ix];chk=q['image_sha256']
     row['idx']=str(j);mm.append(row);parts.append(x);checks.append(chk)
    ds=cls.CropDS(np.stack(parts),mm,'IR',False,no_context=True);num=0
    for j in range(128):
     x,f,y,c=ds[j];assert x.shape==(1,128,80) and h((x[0]*255).round().byte().numpy().tobytes())==checks[j] and y==int(mm[j]['label']=='hotspot');num+=int(y==1);checked+=1
    assert num==64
print('quota tables verified',len(stats),'batches per table',1920,'dry_run_classification_inputs',checked,'new_images_trained',False,'positive_extra_exposures_min_median_max',stats)
