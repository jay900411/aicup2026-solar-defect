"""官方類別兩臂的正式判讀：同 53 個正常誤報，分開折內排序與合併部署篩選。只讀訓練留出，拒絕部分結果。"""
import argparse
import json
import math
import os
import runpy
import sys
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gray_label_study import MODES, expected_names, load_and_check, need, require_complete, sha


def avg(d): return sum(d.values(),F(0))/len(d)


def measure(scores, folds, entities, budget, separate, flights=None):
    need(scores and set(scores)==set(folds) and set(entities)<=set(scores), '分數／模組成員不符')
    need(all(math.isfinite(z) for z in scores.values()), '含非有限分數')
    by=defaultdict(list)
    for k,f in folds.items(): by[f if separate else 0].append(k)
    normal_count=len(scores)-len(entities);need(entities and 0<budget<=normal_count, '誤報預算或標註數不符')
    count=Counter(entities.values()); tot=defaultdict(F); fp={f:F(0) for f in set(folds.values())};fp_flight=defaultdict(F); thresholds={}
    for group,keys in sorted(by.items()):
        ns=sorted((scores[k] for k in keys if k not in entities),reverse=True);need(ns,'分層中沒有正常觀測')
        b=F(budget*len(ns),normal_count);t=ns[math.ceil(b)-1];at=ns.count(t);w=(b-sum(x>t for x in ns))/at
        need(0<w<=1,'門檻同分比例不符');thresholds[group]={'threshold':t,'ties':at,'expected_fp':str(b),'tie_weight':str(w)}
        group_fp=F(0)
        for k in keys:
            z=scores[k]; c=1 if z>t else w if z==t else 0
            if k in entities: tot[entities[k]]+=c
            elif c:
                group_fp+=c;fp[folds[k]]+=c
                if flights is not None:fp_flight[flights[k]]+=c
        need(group_fp==b,'逐正常觀測誤報數沒有等於該組預算')
    need(sum(fp.values())==budget,'實際誤報總數不符')
    er={e:tot[e]/n for e,n in count.items()}
    return {'entity':er,'mean':avg(er),'obs':sum(tot.values(),F(0))/len(entities),'fp':fp,'fp_flight':dict(fp_flight),'thresholds':thresholds}


def compare(a,b,two_sided):
    need(set(a)==set(b) and bool(a),'比較實體集合不符')
    plus=sum(a[e]>b[e] for e in a);minus=sum(a[e]<b[e] for e in a);n=plus+minus
    high=max(plus,minus) if two_sided else plus
    tail=F(sum(math.comb(n,i) for i in range(high,n+1)),2**n)
    p=min(F(1),2*tail) if two_sided else tail; delta=avg(a)-avg(b)
    concordant = delta*(plus-minus)>0
    return {'difference':float(delta),'difference_exact':str(delta),'plus':plus,'minus':minus,'ties':len(a)-n,
            'p':float(p),'p_exact':str(p),'two_sided':two_sided,'concordant_direction':concordant,
            'meets':(abs(delta) if two_sided else delta)>=F(1,10) and p<=F(1,60) and concordant}


def prior_entities(entry,sizes):
    at=entry['normals_at_thr'];xs=entry['entity_caught'];need(type(at) is int and at>0 and set(xs)==set(sizes),'CNN 實體或同分數不符')
    vals={}
    for e,n in sizes.items():
        den=n*at;scaled=xs[e]*den
        need(math.isfinite(scaled) and abs(scaled-round(scaled))<1e-6 and 0<=round(scaled)<=den,'無法由未捨入值還原 CNN 實體比例')
        vals[e]=F(round(scaled),den)
    return vals


def check_training(v,p,mode,f):
    a=v['args'];s=v['setup']; ef=str(f)
    cfg={**p['args'],'question':mode,'fold':f,'check_batch':False,'test_gray':False}
    need(all(a.get(k)==x for k,x in cfg.items()) and 'test_gray' not in v,'訓練／評分設定不符或混入測試')
    need(v['steps']==s['planned_steps']==p['expected_steps'][ef] and s['step_budget']=='per_epoch','實際更新不是完整逐輪')
    need((s['question'],s['fold'],s['pos_balance'],s['pos_entities'])==(mode,f,'none',None),'組題或目標取樣錯誤')
    n=p['expected_held'][ef];h=p['expected_held_hot'][ef];pos=444-h
    need((s['held'],s['held_hot'],s['test_gray'],s['held_frames_by_fold'])==(n,h,0,{ef:n}) and len(v['held'])==n,'不是全折留出輸出')
    need((s['train_pos'],s['neg_pool'],s['n_neg_per_epoch'])==(pos,26257-(n-h),6*pos),'訓練池／負例數不符')
    need(s['epoch_microbatches']==[math.ceil(7*pos/a['micro'])]*3,'每輪小批次數不符')
    digest=s['full_target_plan_sha256'];need(len(digest)==64 and digest.startswith(p['target_sha256_prefix'][ef]),'整輪排程和 CPU 收據不符')
    need(s['reference_policy']==('gray-label-v1' if mode=='examples' else None),'示範政策不符');return digest


def collect(root,plan,raw):
    dest=root/plan['out'];out=dest/'comparison.json';need(not out.exists(),'判讀已存在，不覆寫')
    need((dest/'plan.json').read_bytes()==raw,'實際工作使用的登記檔不同')
    require_complete((dest/'DONE').read_text(encoding='ascii').strip(),{p.parent.name for p in dest.glob('*/result.json')},plan)
    digests=json.loads((dest/'outputs.sha256.json').read_bytes());need(set(digests)==expected_names(plan),'結果指紋成員不符')
    return _read_verified_sources(root,plan,raw,out,{n:dest/n for n in expected_names(plan)},digests)


def _read_verified_sources(root,plan,raw,out,folders,digests,recovery=None):
    """由已驗過各自完成條件的入口呼叫；原單次 collect 的非零拒絕規則不變。"""
    names=expected_names(plan)
    need(set(folders)==set(digests)==names and len({f.resolve() for f in folders.values()})==len(names),'正式結果來源不完整或共用路徑')
    need(not out.exists(),'判讀已存在，不覆寫')
    trainer_rel=root/'code_releases'/plan['trainer_release'];os.environ.update(SP_ROOT=str(root),CUDA_VISIBLE_DEVICES='')
    locked=runpy.run_path(str(trainer_rel/'vlm_train_ir_gray.py'));qmod=runpy.run_path(str(trainer_rel/'gray_label_packet.py'))
    build_bank=runpy.run_path(str(trainer_rel/'gray_label_refs.py'))['build_bank']
    sys.path.insert(0,str(root/plan['code']));from spkit.data.labelme import load_train_gt
    from spkit.data.splits import load_groups
    split=json.loads((root/plan['split']).read_bytes()); ent=json.loads((root/plan['entities']).read_bytes()); groups=load_groups(str(root/plan['groups']))
    gt=load_train_gt(str(root/'data/train/9_16_train_set/train'),modalities=('IR',));fs={};gs={};ei={};eg={};efold={}
    for key,rows in gt.items():
        fr=PurePosixPath(key).stem
        for i,row in enumerate(rows):
            if len(row['points'])<3 or row['label'] not in ('hotspot','solar_panel'):continue
            iid=f'{key}|{i}';fs[iid]=split[fr];gs[iid]=groups[fr]
            if row['label']=='hotspot':
                e=ent[f'{fr}|{i}'];ei[iid]=e
                need(eg.setdefault(e,gs[iid])==gs[iid] and efold.setdefault(e,fs[iid])==fs[iid],'實體表跨航次或跨折')
    need((len(fs),len(ei),len(ent),len(set(ei.values())))==(26701,444,444,57),'真值單位與登記不符')
    prior=json.loads((root/plan['prior']).read_bytes());sizes=Counter(ei.values());need(prior['decidable'] and not prior['missing'],'CNN 對照不完整')
    controls={m:prior_entities(prior['readout'][m]['0.002'],sizes) for m in ('B','M11','C3e')}
    best=max(controls,key=lambda m:avg(controls[m]));need(best==plan['comparison_cnn'],'原先最高的 CNN 對照不符')
    per_arm={m:{} for m in MODES};full_plans={};record={}
    for f in (1,2,3,4):
        wanted={k for k in fs if fs[k]==f}; bank_counts=build_bank({k:v for k,v in gt.items() if split[PurePosixPath(k).stem]!=f},groups,split,ent,f).counts()
        for mode in MODES:
            name=f'{mode}_f{f}_s0';folder=folders[name];data=(folder/'result.json').read_bytes();need(sha(data)==digests[name],name+' 結果不符已核實的來源指紋')
            v=json.loads(data); digest=check_training(v,plan,mode,f);need(full_plans.setdefault(f,digest)==digest,name+' 兩臂完整目標排程不同')
            a=v['args'];need((root/a['out']).resolve()==folder.resolve() and all(Path(a[k]).resolve()==(root/plan[n]).resolve() for k,n in (('code','code'),('split_json','split'),('entity_json','entities'))),name+' 檔案血統錯誤')
            need((v['model'],v['revision'],v['prompt'],v['targets'])==(locked['MODEL'],locked['REV'],qmod['QUESTION'],locked['TARGETS']),name+' 模型、問句或訓練層不符')
            need(v['setup']['reference_sources']==(bank_counts if mode=='examples' else None),name+' 示範來源不符')
            rows={}
            for k,h,z in v['held']:
                need(k in wanted and k not in rows and h==int(k in ei) and math.isfinite(z),name+' 含錯誤、重複或非有限的留出觀測');rows[k]=z
            need(set(rows)==wanted,name+' 待判模組集合不符');per_arm[mode].update(rows)
            record[name]={'steps':v['steps'],'held':len(rows),'result_sha256':digests[name],'target_plan_sha256':digest}
    computed={};report={}
    for mode,sc in per_arm.items():
        computed[mode]={};report[mode]={}
        for alloc in ('pooled','within'):
            m=measure(sc,fs,ei,plan['false_calls'],alloc=='within',gs);vals=m['entity'];computed[mode][alloc]=vals
            by=lambda mapping:{str(g):[float(avg({e:x for e,x in vals.items() if mapping[e]==g})),sum(v==g for v in mapping.values())] for g in sorted(set(mapping.values()))}
            report[mode][alloc]={'entity_recall':float(m['mean']),'entity_recall_exact':str(m['mean']),'obs_recall':float(m['obs']),'entities_half':sum(v>=F(1,2) for v in vals.values()),
                'entity_exact':{e:str(x) for e,x in vals.items()},'by_flight':by(eg),'by_fold':by(efold),'fp_by_fold':{k:float(v) for k,v in m['fp'].items()},'fp_by_flight':{k:float(v) for k,v in m['fp_flight'].items()},'thresholds':m['thresholds']}
    refs=compare(computed['examples']['within'],computed['direct']['within'],True)
    screen={m:compare(computed[m]['pooled'],controls[best],False) for m in MODES};eligible=[m for m in MODES if screen[m]['meets']]
    selected=max(eligible,key=lambda m:avg(computed[m]['pooled'])) if eligible else None  # MODES 直接問在前，完全同分取直接問
    result={'study':plan['study'],'plan_sha256':sha(raw),'inputs':record,'readout':report,'within_examples_minus_direct':refs,'cnn':best,'cnn_pooled_recall':float(avg(controls[best])),
            'deployment_screens':screen,'eligible_for_deployment_check_only':selected,'test_scored':False}
    if recovery is not None:
        result['original_study']=result['study'];result['study']=recovery['attempt'];result['attempt_provenance']=recovery
        result['numerical_screen_in_recovery_only']=result.pop('eligible_for_deployment_check_only')
    with out.open('x',encoding='utf-8') as h:json.dump(result,h,ensure_ascii=False)
    brief={m:{k:{t:v for t,v in a.items() if t!='entity_exact'} for k,a in rr.items()} for m,rr in report.items()}
    print(json.dumps({**{k:v for k,v in result.items() if k not in ('inputs','readout')},'readout':brief,'sha256':sha(out.read_bytes())},ensure_ascii=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--plan',required=True);ap.add_argument('--plan-sha256',required=True);a=ap.parse_args()
    root=Path(os.environ.get('SP_ROOT') or Path(sys.executable).parents[2]).resolve();p,raw=load_and_check(root,Path(a.plan),a.plan_sha256);collect(root,p,raw)
