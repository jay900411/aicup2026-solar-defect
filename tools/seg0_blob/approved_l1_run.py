"""用已登記的正式分類器跑一組；旁讀抽樣、權重與最後一輪 logits，不改網路、損失或排程。"""
import argparse
import hashlib
import json
import math
import os
import struct
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from approved_l1_classifier import (AREA, ROOT, TRAINER, GEN, ARMS, VIEWS, SUBSET_SHA,
                                    trainer_files, need, read, enc, sha, hashfile, excl)


def run(arm, seed, bs, probe):
    import numpy as np
    import torch
    import cv2
    from torch.optim.optimizer import register_optimizer_step_post_hook
    sys.path.insert(0,str(TRAINER/'src'));sys.path.insert(0,str(GEN))
    import spkit.train_cls as cls
    from fold_refiner_gpu_probe import card,process_memory
    need(arm in ARMS and seed in (0,1,2) and (bs in (8,32,64,128) if probe else bs==128),'unexpected configuration')
    trainer_files();need(Path(cls.__file__).resolve()==(TRAINER/'src/spkit/train_cls.py').resolve(),'wrong imported training module');rec=read(AREA/'prepared.json');need(rec['approval_sha256']==SUBSET_SHA and rec['review_used']==0 and rec['released_pairs']==224,'missing scoped approval')
    for k,h in rec['files'].items():need(hashfile(AREA/k)==h,'changed access manifest: '+k)
    stem='probe' if probe else arm
    for v in VIEWS:
        d=AREA/f'{stem}_{v}'
        for f,h in rec['catalog'][d.name].items():need(hashfile(d/f)==h,'changed dataset: '+d.name+'/'+f)
    torch.set_num_threads(2);cv2.setNumThreads(1); epochs=1 if probe else 12;groups=ROOT/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'
    native,sim=[AREA/(stem+'_'+v) for v in VIEWS];full=cls.load_manifest(native/'manifest_IR.csv');ts,vs=cls.split_rows(full,str(groups),'1','json',False,str(AREA/'split.json'))
    ntr=len(ts);need(ntr==(384 if probe else rec['fit']) and all(r['group']!='G04' for r in ts),'unauthorised train split');sample_steps=ntr//bs;steps=epochs*sample_steps
    if probe:
        split_fn=cls.split_rows
        def small_validation(*a,**kw):
            tr,va=split_fn(*a,**kw);return tr,va[:min(256,2*bs)]
        cls.split_rows=small_validation;vs=vs[:min(256,2*bs)]
    else:need(len(vs)==2*rec['held_observations'] and all(s['key'].startswith('exam/') for s in vs),'incorrect held-out membership')
    out=AREA/(f'probe_b{bs}' if probe else f'{arm}_s{seed}');out.mkdir(exist_ok=False)
    free=card()['free_mib'];prev={32:8,64:32,128:64}.get(bs) if probe else 128
    if prev:
        smaller=read(AREA/f'probe_b{prev}/observed.json');need(smaller['verified'] and smaller['batch']==prev and smaller['probe'],'preceding memory check absent');base=smaller['dedicated_max']/2**20
        # 留出已量過的全程序用量加餘裕；升批時保守外推後仍逐級真量。
        reserve=math.ceil(base*(bs/prev if probe else 1.0))+1536
    else:reserve=4096
    need(free>=reserve,'GPU memory headroom below measured requirement')
    modelref=[]; head0=[]; initial=[];mem=[];it=0;first_ids=[]; traces=hashlib.sha256(); labels=read(AREA/'pair-inputs.json');seen_pairs=Counter();checked=set(); eval_ids=[];logits=[]
    model_init=cls.Net.__init__; old_get=cls.CropDS.__getitem__;sim_get=cls.CropDS._get_sim_arr
    def sample():
        m=process_memory();mem.append(m);need(m['shared_bytes']<=512*2**20 and m['shared_bytes']-mem[0]['shared_bytes']<=256*2**20 and card()['free_mib']>=1024,'GPU safety stop')
    def output_hook(model, args, result):
        if not model.training and it==steps:logits.append(result[0].detach().float().cpu().numpy())
    def init(model,*args,**kw):
        model_init(model,*args,**kw); hh=hashlib.sha256()
        for k,t in sorted(model.state_dict().items()):hh.update(k.encode());hh.update(t.detach().cpu().contiguous().numpy().tobytes())
        initial.append(hh.hexdigest());head0.append(model.head_cls.weight.detach().cpu().clone());modelref.append(model);model.register_forward_hook(output_hook)
    def get_sim(ds,k):
        ds._l1_audit_view=int(k)+1;return sim_get(ds,k)
    def get(ds,i):
        ds._l1_audit_view=0; ans=old_get(ds,i); r=ds.rows[i]; idx=int(r['idx'])
        if ds.train:
            view=ds._l1_audit_view;traces.update(struct.pack('<IB',idx,view));need(int(ans[2])==cls.CLASSES.index(r['label']),'target at real loader differs')
            if len(first_ids)<bs:first_ids.append(idx)
            if not probe and str(idx) in labels:
                seen_pairs[idx]+=1
                if (idx,view) not in checked:
                    arr=sim_get(ds,view-1) if view else ds._get_arr();need(sha(arr[idx,0].tobytes())==labels[str(idx)][arm],'real input substitute disagrees with the visual release');checked.add((idx,view))
        elif it==steps:eval_ids.append(idx)
        return ans
    def on_step(opt,args,kw):
        nonlocal it
        it+=1
        if it==1:
            delta=float((modelref[0].head_cls.weight.detach().cpu()-head0[0]).abs().max());need(delta>0 and math.isfinite(delta) and len(first_ids)==bs,'no real labelled optimizer step');sample();excl(out/'first.json',{'seed':seed,'arm':arm,'probe':probe,'batch':bs,'head_change':delta,'first_draw_sha':sha(enc(first_ids)),'init_sha':initial[0],'prepared_sha':hashfile(AREA/'prepared.json')})
        if it==steps or (not probe and it%sample_steps==0):sample()
    cls.Net.__init__=init;cls.CropDS.__getitem__=get;cls.CropDS._get_sim_arr=get_sim;handle=register_optimizer_step_post_hook(on_step)
    args=['--crops',str(native),'--sim-crops',str(sim),'--mod','IR','--groups',str(groups),'--protocol','json','--split-json',str(AREA/'split.json'),'--fold','1','--no-context','--epochs',str(epochs),'--bs',str(bs),'--p-sim','0.5','--seed',str(seed),'--ckpt','none' if probe else 'last','--save-epochs',str(epochs),'--workers','0','--out',str(out)]
    excl(out/'args.json',{'relative_datasets':[native.name,sim.name], 'epochs':epochs,'bs':bs,'seed':seed,'fit':len(ts),'eval':len(vs),'primary_script':rec['trainer_files']['src/spkit/train_cls.py'],'workers':0,'sim_probability':.5})
    torch.cuda.reset_peak_memory_stats();sys.argv=[cls.__file__,*args]
    try:cls.main()
    finally:handle.remove()
    sample();need(it==steps and len(initial)==1 and eval_ids==[int(s['idx']) for s in vs],'incomplete updates or wrong final validation order');raw=np.concatenate(logits);need(raw.shape==(len(vs),3) and np.isfinite(raw).all(),'bad logits');pc=np.load(out/f'val_probs_cls_ep{epochs}.npy',allow_pickle=False);p=torch.from_numpy(raw).softmax(1).numpy();need(np.allclose(p,pc,rtol=1e-5,atol=1e-7),'saved probabilities do not match actual final outputs')
    vr=read(out/'val_rows.json')['rows'];need(len(vr)==len(vs) and all(all(str(w[k])==str(v[k]) for k in ('key','obj','label','cat','quad')) for w,v in zip(vr,vs,strict=True)),'validation record identity mismatch')
    np.save(out/'last_logits.npy',raw,allow_pickle=False);weights=None
    if not probe:
        ck=torch.load(out/'last.pt',map_location='cpu',weights_only=True);need(ck['epoch']==12 and ck['arch']=='convnext_tiny' and ck['no_context'] and not ck['no_feat'] and ck['norm']=='none' and ck['in_chans']==1 and tuple(ck['crop_hw'])==(128,80) and abs(ck['p_sim']-.5)<1e-8 and torch.equal(ck['model']['head_cls.weight'],modelref[0].head_cls.weight.detach().cpu()),'bad final checkpoint'); weights=hashfile(out/'last.pt');need(len(seen_pairs)>0 and set(seen_pairs)<=set(map(int,labels)),'no approved inputs or leaked role')
    info={'verified':True,'probe':probe,'seed':seed,'arm':arm,'batch':bs,'epochs':epochs,'steps':it,'init_model':initial[0],'draws_sha':traces.hexdigest(),'eval_order_sha':sha(enc(eval_ids)),'fit':ntr,'eval':len(eval_ids),'released_ids_drawn':len(seen_pairs),'released_draws':sum(seen_pairs.values()),'pair_counts':dict(sorted(seen_pairs.items())),'checked_id_views':len(checked),'prepared_sha':hashfile(AREA/'prepared.json'),'runner_sha':hashfile(Path(__file__).resolve()),'logits_sha':hashfile(out/'last_logits.npy'),'weights_sha':weights,'dedicated_max':max(v['dedicated_bytes'] for v in mem),'shared_max':max(v['shared_bytes'] for v in mem),'torch_peak':torch.cuda.max_memory_allocated()};excl(out/'observed.json',info)
    print(json.dumps({k:info[k] for k in ('verified','probe','arm','seed','batch','steps','released_ids_drawn','dedicated_max','shared_max')}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',required=True,choices=ARMS);p.add_argument('--seed',type=int,required=True);p.add_argument('--bs',type=int,default=128);p.add_argument('--probe',action='store_true');a=p.parse_args();run(a.arm,a.seed,a.bs,a.probe)
