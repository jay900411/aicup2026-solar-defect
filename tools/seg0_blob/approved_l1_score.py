"""正式分類對照的末輪讀數；同一張在兩種成像是同一觀測，不合併當兩個航次。"""
import argparse
import hashlib
import json
import math
import sys
from collections import Counter,defaultdict
from itertools import groupby
from pathlib import Path


def rank2(scores):
    """升序名次的兩倍；原本同分的成員永遠同分。"""
    out=[0]*len(scores); start=1
    for _,it in groupby(sorted(range(len(scores)),key=scores.__getitem__),key=scores.__getitem__):
        ix=list(it); r2=2*start+len(ix)-1
        for i in ix:out[i]=r2
        start+=len(ix)
    return out


def readout(scores,ys,tracks,k):
    n=len(scores)
    if not (len(ys)==len(tracks)==n and 0<k<=n and all(math.isfinite(v) for v in scores)):
        raise ValueError('invalid rank sample')
    pos=sum(ys); lengths=Counter(t for t,y in zip(tracks,ys,strict=True) if y);groups=len(lengths)
    if None in lengths:raise ValueError('untracked positive; cannot assign equal-track weight')
    weights=[pos/(groups*lengths[t]) if y else 1. for y,t in zip(ys,tracks,strict=True)];hit=0;seen=0;wt=wp=ap=wap=0.;ties=0;interval=None;expected=None
    for _,it in groupby(sorted(range(n),key=scores.__getitem__,reverse=True),key=scores.__getitem__):
        ix=list(it); a=sum(ys[i] for i in ix);m=len(ix);b=math.fsum(weights[i] for i in ix if ys[i]);wt+=math.fsum(weights[i] for i in ix);wp+=b
        if seen<k<=seen+m:
            take=k-seen;interval=[hit+max(0,take-(m-a)),hit+min(take,a)];expected=hit+take*a/m
        seen+=m;hit+=a;ap+=a*hit/seen;wap+=b*wp/wt;ties+=m if m>1 else 0
    return {'n':n,'hot':int(pos),'tracks':groups,'k':k,'ap':ap/pos if pos else None,'track_ap':wap/pos if pos else None,'top_range':interval,'top_expected':expected,'tied_observations':ties}


def run(tag):
    import numpy as np
    root=Path(sys.executable).parents[2];rel=root/'code_releases'/tag;h=lambda b:hashlib.sha256(b).hexdigest();data=(rel/'bundle.json').read_bytes()
    if tag!='solar-hotspot-'+h(data)[:12] or any(h((rel/k).read_bytes())!=v for k,v in json.loads(data).items()):raise ValueError('wrong experiment release')
    sys.path.insert(0,str(rel));from approved_l1_classifier import AREA,ARMS,VIEWS,enc,hashfile,read,need,SUBSET_SHA
    a=AREA;terminal=read(a/'trained.json');need(read(a/'state.json')['status']=='trained' and terminal['release']==h(data) and terminal['prepared']==hashfile(a/'prepared.json'),'not a settled experiment');rec=read(a/'prepared.json');need(rec['approval_sha256']==SUBSET_SHA and rec['review_used']==0 and all(hashfile(a/n)==v for n,v in rec['files'].items()),'wrong sources in validation');rows=read(a/'rows.json');exam=[r for r in rows if r['role']=='exam'];need(len(exam)==2*rec['held_observations'] and len({(r['id'],r['view']) for r in exam})==len(exam),'missing or duplicated exam rows');keysets={v:{r['id'] for r in exam if r['view']==v} for v in VIEWS};need(keysets['s61']==keysets['native'],'unmatched views')
    by=defaultdict(list)
    for i,r in enumerate(exam):by[r['group'],r['view']].append(i)
    scores={}; probs={}; stats={}; proofs={}; change={}; outcomes={}; expected_keys={f'{arm}_s{s}' for s in range(3) for arm in ARMS};need(set(terminal['receipts'])==expected_keys,'missing final run')
    for arm in ARMS:
        for s in range(3):
            name=f'{arm}_s{s}';d=a/name;v=read(d/'observed.json');need(hashfile(d/'observed.json')==terminal['receipts'][name] and v['verified'] and v['steps']==1920 and v['fit']==rec['fit'] and v['eval']==len(exam) and v['prepared_sha']==terminal['prepared'] and v['logits_sha']==hashfile(d/'last_logits.npy') and v['weights_sha']==hashfile(d/'last.pt'),'wrong final outputs: '+name); proofs[arm,s]=v
            vr=read(d/'val_rows.json')['rows'];need(len(vr)==len(exam) and all(x['key']==f"exam/{r['view']}/{r['id']}" and x['label']==r['label'] for x,r in zip(vr,exam,strict=True)),'wrong object keyed to a score');lg=np.load(d/'last_logits.npy',allow_pickle=False).astype('float64');need(lg.shape==(len(exam),3) and np.isfinite(lg).all(),'bad raw scores');scores[arm,s]=lg[:,1]-np.logaddexp(lg[:,0],lg[:,2]); p=np.exp(lg-lg.max(axis=1,keepdims=True));probs[arm,s]=p/p.sum(axis=1,keepdims=True)
    for s in range(3):
        u,v=[proofs[t,s] for t in ARMS];need(all(u[k]==v[k] for k in ('init_model','draws_sha','eval_order_sha','steps','prepared_sha','pair_counts')),'seed comparison not paired')
    for (flight,view),ix in sorted(by.items()):
        rs=[exam[i] for i in ix]; ids=[r['id'] for r in rs];y=[int(r['label']=='hotspot') for r in rs];ts=[r['track'] for r in rs];k=math.ceil(.05*len(rs)); picked={}; preds={};name=f'{flight}/{view}';stats[name]={};neg=np.asarray([r['rel_p95'] for r in rs if r['label']=='solar_panel']);cut=float(np.quantile(neg,.8)) if len(neg) else None;bright=np.array([not yy and cut is not None and r['rel_p95']>=cut for r,yy in zip(rs,y,strict=True)])
        for arm in ARMS:
            ranks=[];pp=[];dst={}
            for s in range(3):
                ss=scores[arm,s][ix].tolist();ranks.append(rank2(ss));pp.append(probs[arm,s][ix]);dst['seed'+str(s)]=readout(ss,y,ts,k)
            total=list(map(sum,zip(*ranks,strict=True)));po=np.stack(pp).mean(0);pred=(po.argmax(1)==1);yy=np.array(y,bool);req=readout(total,y,ts,k);order=sorted(range(len(rs)),key=lambda j:(-total[j],ids[j]));picked[arm]=set(order[:k]);preds[arm]=pred
            req.update({'bright_normals':int(bright.sum()),'bright_fp_argmax':int((pred&bright).sum()),'fp_argmax':int((pred&~yy).sum()),'tp_argmax':int((pred&yy).sum()),'tracks_at_budget':len({ts[i] for i in picked[arm] if y[i]}),'bright_normals_at_budget':int(sum(bright[i] for i in picked[arm]))});dst['ensemble']=req;stats[name][arm]=dst
        src=picked['source'];gan=picked['approved']; change[name]={'gained_hot_observations':sum(y[i] for i in gan-src),'lost_hot_observations':sum(y[i] for i in src-gan),'gained_hot_tracks':len({ts[i] for i in gan-src if y[i]}),'lost_hot_tracks':len({ts[i] for i in src-gan if y[i]})};
    primary=stats['G04/s61'];u,v=[primary[t]['ensemble'] for t in ARMS];num=sum(primary['approved']['seed'+str(s)]['ap']>primary['source']['seed'+str(s)]['ap'] for s in range(3));lo,hi=v['top_range'][0]-u['top_range'][1],v['top_range'][1]-u['top_range'][0];outcomes={'primary':'G04/s61','ensemble_ap_delta':v['ap']-u['ap'],'track_ap_delta':v['track_ap']-u['track_ap'],'paired_seeds_ap_up':num,'top_hit_delta_range':[lo,hi],'gate':'inconclusive_due_to_boundary_ties' if lo<0<=hi and v['ap']>u['ap'] and num>=2 and v['track_ap']>=u['track_ap'] else ('supports_further_validation' if v['ap']>u['ap'] and num>=2 and lo>=0 and v['track_ap']>=u['track_ap'] else 'does_not_meet_preregistered_gate')};rr={'outputs':terminal['receipts'],'prepared_sha256':terminal['prepared'],'release':tag,'protocol_sha256':hashfile(rel/'protocol.md'),'source_subset_sha256':SUBSET_SHA,'raw_source_vs_approved_only':True,'actual_approved_coverage':{str(s):proofs['approved',s]['released_ids_drawn'] for s in range(3)},'actual_approved_draws':{str(s):proofs['approved',s]['released_draws'] for s in range(3)},'metrics':stats,'changes':change,'result':outcomes,'upload':False}
    p=a/'classification_result.json';b=enc(rr)
    if p.exists():need(p.read_bytes()==b,'existing classification result differs')
    else:
        with p.open('xb') as f:f.write(b)
    need(p.read_bytes()==b,'result readback mismatch');print(json.dumps({'outcome':outcomes,'actual_approved_coverage':rr['actual_approved_coverage'],'actual_approved_draws':rr['actual_approved_draws'],'results_sha256':h(b),'primary_g04':{view:stats['G04/'+view] for view in VIEWS},'g04_changes':{v:change['G04/'+v] for v in VIEWS}},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--release',required=True);run(p.parse_args().release)
