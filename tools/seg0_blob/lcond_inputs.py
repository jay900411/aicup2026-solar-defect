"""將已凍結的來源標記送入模型、並鎖定成品請求。位置提示是獨立張量，絕不把標籤文字或標線燒進圖中。"""
import csv,hashlib,json
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np

ROOT=Path(sys.executable).parents[2]; STORE=ROOT/'runs/research_20261202'; AREA=STORE/'labelled_gan_L1'; LEDGER=STORE/'lcond_labels_v1'; BASE=ROOT/'runs/synth_keep/aicup_synth'
CORE=(56894,60882,57157,61176,58981,58158,56402,61605)
ROI_HASH={'lcond_2b_roi_v1.npz':'b7ac3fbdc492418ad4f515c0e3689d808e42b296c377196b125b95f5723183ba','lcond_2f_roi_v1.npz':'f4a4d1689327d8cb56517d15cccda5863726b426ab029bffc7c8197a82859e20'}
def need(x,m):
    if not x:raise ValueError(m)
def enc(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode('utf-8')
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_bytes())
def newfile(p,b):
    if p.exists():need(p.read_bytes()==b,'existing file differs: '+p.name)
    else:
        with p.open('xb') as f:f.write(b)
    need(p.read_bytes()==b,'readback mismatch: '+p.name)

def rowlabel(r):
    return {k:r[k] for k in ('id','label','subtype','subtype_source','reason','source','key','frame','group','component','split')}

class Images:
    def __init__(self):
        self.ar={};self.mask={}
        for store,stem in [('base','merged2f'),('extra','merged2bii')]:
            for view in ('s61','native'):self.ar[store,view]=np.load(BASE/(stem+'_'+view)/'crops_IR.npy',mmap_mode='r',allow_pickle=False)
        for name,dg in ROI_HASH.items():
            p=STORE/name;need(sha(p.read_bytes())==dg,'wrong ROI witness '+name)
            with np.load(p,allow_pickle=False) as z:
                for store,it,mt in ([('base','ids','roi')] if 'ids' in z.files else [('base','base_ids','base_roi'),('extra','extra_ids','extra_roi')]):
                    ids=z[it];m=z[mt];need(m.shape==(len(ids),128,80) and m.dtype==np.uint8,'bad ROI array')
                    for ix,val in zip(ids,m,strict=True):
                        key=store,int(ix);need(key not in self.mask,'duplicate ROI row');self.mask[key]=val
        self.zero=np.zeros((128,80),np.uint8)
    def pixels(self,r,view):
        x=np.asarray(self.ar[r['store'],view][r['idx'],0]);need(sha(x.tobytes())==r[view+'_sha256'],'pixels/label mismatch: '+r['id']);return x
    def roi(self,r):
        if r['source']=='official':return self.zero,False,False
        m=self.mask[r['store'],r['idx']]; nonempty=bool(m.any());expected=r['subtype']!='no_added_lesion'
        need(expected or not nonempty,'unexpected normal ROI');return m,nonempty,expected and not nonempty

def ordered(rows,tag):return sorted(rows,key=lambda r:sha((tag+'|'+r['id']).encode()))

def choose_plan(rows,bank):
    by={r['id']:r for r in rows};out=[];used=set()
    def add(r,role,view):
        need(r['id'] not in used and (r['split']=='train' if role=='staged_train' else r['split'] in ('dev','review','quarantine')),'request overlap/split');used.add(r['id'])
        need(not bank.roi(r)[2],'request invisible by known geometry');out.append({'seq':len(out),'role':role,'source_view':view,'source_pixel_sha256':r[view+'_sha256'],'label_hash':sha(enc(rowlabel(r))),'prelabel':rowlabel(r)})
    for i in CORE:add(by['base:'+str(i)],'core','s61')
    # 固定六個新增的教學例：拆出亮區內斷框、兩側暗影、真實官標熱點與偏亮正常。選樣不看模型輸出。
    for i in (59236,):add(by['base:'+str(i)],'detail','s61')
    used_frames={x['prelabel']['frame'] for x in out};dev=[r for r in rows if r['split'] in ('dev','quarantine','review') and r['id'] not in used and not bank.roi(r)[2]]
    def pick(cand,tag,view):
        c=next((r for r in ordered(cand,tag) if r['id'] not in used and r['frame'] not in used_frames),None);need(c is not None,'missing intended review source: '+tag); add(c,'detail',view);used_frames.add(c['frame']);return c
    for i in range(2):pick([r for r in dev if r['subtype']=='broken_ring'],'broken-review'+str(i),'s61')
    pos=[r for r in dev if r['source']=='official' and r['label']=='hotspot'];first=pick(pos,'official-hot-1','native');pick([r for r in pos if r['track']!=first['track']],'official-hot-2','native')
    neg=[r for r in dev if r['source']=='official' and r['label']=='solar_panel'];cut=np.quantile([r['rel_p95'] for r in neg],.8);pick([r for r in neg if r['rel_p95']>=cut],'official-normal-bright','native')
    pick([r for r in dev if r['subtype']=='bright_region'],'bright-source-normal','s61');pick([r for r in dev if r['subtype']=='glare'],'round-source-normal','s61')
    # 少量可追溯的暫存對，不是核准訓練包。每類至少一筆；僅 train 分割有將來被考慮的資格。
    bags=defaultdict(list)
    for r in rows:
        if r['split']=='train' and not bank.roi(r)[2]:bags[r['label'],r['subtype']].append(r)
    for group,items in sorted(bags.items()):
        frames=set(); target=min(16,len({x['frame'] for x in items})); n=0
        for r in ordered(items,'export:'+str(group)):
            if r['frame'] in frames or r['id'] in used:continue
            frames.add(r['frame']);add(r,'staged_train','native' if r['source']=='official' and n%2==0 else 's61');n+=1
            if n==target:break
        need(n==target and n>0,'staging family incomplete')
    return out

def freeze_requests(rows):
    from lcond_models import tags
    AREA.mkdir(exist_ok=True); b=Images(); all_ids=set(); tr=Counter();excluded=Counter()
    need(sha((LEDGER/'records.jsonl').read_bytes())=='cf536d19f9ad8ad5ccc8ebdcf3c763b0d03f408d43c040d70cdb1360fe280dd4','wrong frozen source table')
    pins={'merged2f_native':'f12a594eb331a862af3f8c4b92da03ce4702ef577ce50fe4be8b7de8245bfeb9','merged2bii_s61':'c5f25db7727f3aac938fdd0478a52c95ca27e482937a65d21753423037a75a85','merged2bii_native':'c0ff966fd4bd88e718f9b46547a9bb475c8fc205982282aab5387e06201ec6a4'}
    for name,h in pins.items():
        with (BASE/name/'crops_IR.npy').open('rb') as f:need(hashlib.file_digest(f,'sha256').hexdigest()==h,'raw source file changed: '+name)
    for r in rows:
        need(r['id'] not in all_ids,'duplicate source id');all_ids.add(r['id']);tags(r['label'],r['subtype']);
        if r['split']=='train':
            if b.roi(r)[2]:excluded[r['subtype']]+=1
            else:tr[r['label']+'/'+r['subtype']]+=1
    p=choose_plan(rows,b); raw=b''.join(enc(v)+b'\n' for v in p);newfile(AREA/'generation_requests.jsonl',raw);receipt={'ledger_sha256':sha((LEDGER/'records.jsonl').read_bytes()),'requests_sha256':sha(raw),'roles':dict(Counter(x['role'] for x in p)),'fit_label_families':dict(tr),'known_empty_roi_not_fit':dict(excluded),'roi_sha256':ROI_HASH,'status':'fixed_before_training'};newfile(AREA/'frozen.json',enc(receipt)); return receipt

def requests(rows):
    raw=(AREA/'generation_requests.jsonl').read_bytes();q=read(AREA/'frozen.json'); need(sha(raw)==q['requests_sha256'] and sha((LEDGER/'records.jsonl').read_bytes())==q['ledger_sha256'],'changed prelabels'); lines=[json.loads(v) for v in raw.splitlines()];by={r['id']:r for r in rows};need(len({v['prelabel']['id'] for v in lines})==len(lines),'duplicate request')
    for i,v in enumerate(lines):
        r=by[v['prelabel']['id']];need(v['seq']==i and v['prelabel']==rowlabel(r) and v['label_hash']==sha(enc(rowlabel(r))) and v['source_pixel_sha256']==r[v['source_view']+'_sha256'],'altered frozen request')
    return lines,q

def packed_set(rows,bank,split,device):
    import torch
    from lcond_models import tags
    rr=[r for r in rows if r['split']==split and not bank.roi(r)[2]];need(rr and all(r['group']!='G04' for r in rr),'holdout leak or empty set'); aa={}
    for name in ('s61','native'):
        ar=np.stack([bank.pixels(r,name) for r in rr]);aa[name]=torch.from_numpy(ar).to(device)
    ar=np.stack([bank.roi(r)[0] for r in rr]);aa['roi']=torch.from_numpy(ar).to(device);aa['valid']=torch.tensor([bank.roi(r)[1] for r in rr],device=device);idx=[tags(r['label'],r['subtype']) for r in rr]; aa['y']=torch.tensor([x[0] for x in idx],device=device);aa['t']=torch.tensor([x[1] for x in idx],device=device);return rr,aa

class Sampler:
    def __init__(self,rs):
        self.by=[defaultdict(list) for _ in range(4)]; byflight=defaultdict(list)
        for r in rs:
            if r['source']=='official' and r['label']=='solar_panel':byflight[r['group']].append(r['rel_p95'])
        cut={k:np.quantile(v,.8) for k,v in byflight.items()}
        for i,r in enumerate(rs):
            if r['source']=='synthetic': g=0 if r['label']=='hotspot' else 1; k=r['subtype']
            elif r['label']=='hotspot':g=2;k=r['track'] or r['component']
            else:g=3;k=(r['group'],bool(r['rel_p95']>=cut[r['group']]))
            self.by[g][k].append(i)
        need(all(self.by),'four source families required');self.groups=[sorted(v) for v in self.by]
    def draw(self,rng,step,n):
        idx=[]; native=[]; slots=[]
        for j in range(n):
            g=(j+step)%4;keys=self.groups[g];k=keys[int(rng.integers(len(keys)))];pool=self.by[g][k];idx.append(pool[int(rng.integers(len(pool)))]);native.append(g>=2 and ((j//4+step)%2==0));slots.append(g)
        return np.array(idx),np.array(native,bool),np.array(slots)

def target_images():
    import torch
    p=ROOT/'code_releases/fold208-7c0986985dac/seg0_frames.json';need(sha(p.read_bytes())=='9354b598aed6a165f4c14e5951040101d497a1797c70c62aa2d955e1e39d4b6f','wrong frame list');f=sorted(read(p)); hold=set(np.random.default_rng(12345).choice(f,len(f)//5,replace=False).tolist()); d=ROOT/'runs/submit/v5c/crops_ir'; w=STORE/'local_target_pixels_v1.json';need(sha(w.read_bytes())=='7974939a51d3cf844e9d6e96a640cad31f6bcf3bc7b87ba7a65a61704c632935','wrong target witness');q=read(w);mp=d/'manifest_IR.csv';need(sha(mp.read_bytes())==q['manifest_sha256'],'target rows changed'); rows=list(csv.DictReader(mp.open(encoding='utf-8-sig',newline=''))); ar=np.load(d/'crops_IR.npy',mmap_mode='r',allow_pickle=False);out=[]
    for group,fs in [('train',set(f)-hold),('hold',hold)]:
        ids=[int(r['idx']) for r in rows if Path(r['key']).stem in fs]; a=np.ascontiguousarray(ar[ids,0]);need(len(ids)==q['counts'][group] and sha(memoryview(a))==q['pixels_sha256'][group],'target pixel/partition mismatch');out.append(torch.from_numpy(a))
    return tuple(out)
