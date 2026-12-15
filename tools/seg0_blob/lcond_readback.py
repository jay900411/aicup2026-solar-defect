"""終止後獨立驗兩臂：重開 EMA、逐筆重畫與校對原標。同背景已知圖樣量原處對比，與判別器自評分開。"""
import argparse,hashlib,json,math,sys
from collections import Counter
from pathlib import Path
import numpy as np

def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_bytes())
def need(x,m):
    if not x:raise ValueError(m)

def low_grid(a):
    v=a.astype(np.float32).reshape(-1,4,32,4,20); m=(v>8);n=m.sum((2,4)); fallback=(v*m).sum((1,2,3,4))/m.sum((1,2,3,4)).clip(min=1);return (np.where(n>0,(v*m).sum((2,4))/n.clip(min=1),fallback[:,None,None])/255).reshape(-1,16)

def distances(a,b):
    # 各自同一固定子集；這量的是全板大尺度明暗，不是熱點真值。
    d=(a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T;return np.sqrt(np.maximum(0,d)).mean()/4

def pattern(kind):
    import cv2
    y,x=np.mgrid[-8:9,-8:9];core=(abs(x)<=3)&(abs(y)<=3);a=np.zeros_like(x,'float32');a[core]=36
    if kind=='one_side' or kind=='two_sides':a[(x>=-6)&(x<=-4)&(abs(y)<=3)]=-24
    if kind=='two_sides':a[(y>=4)&(y<=5)&(abs(x)<=3)]=-12
    if kind=='broken_ring':
        edge=(np.maximum(abs(x),abs(y))<=5)&~core;edge[(x>0)&(y<0)]=False;a[edge]=-19
    if kind=='glare':a=34*np.exp(-(x*x+y*y)/12)
    return np.rint(cv2.GaussianBlur(a.astype(np.float32),(5,5),.6)).astype('int16')

def audit(tag):
    import torch
    r=Path(sys.executable).parents[2];rr=r/'code_releases'/tag;need(tag=='lcond-'+sha((rr/'bundle.json').read_bytes())[:12],'release mismatch');need(all(sha((rr/k).read_bytes())==v for k,v in read(rr/'bundle.json').items()),'release member changed');sys.path.insert(0,str(rr));import lcond_inputs as inp;import lcond_train as train;import lcond_models as net;import local_pair_renderer as old;from lcond_labels import verify
    A=inp.AREA; state=read(A/'state.json'); done=read(A/'result.json');need(state['status']=='verified' and done['same_schedule'] and not done['approved'],'job not complete'); rows,_=verify(r);by={x['id']:x for x in rows}; plan,fr=inp.requests(rows); bank=inp.Images();torch.set_num_threads(2);dev='cuda' if train.card()['free_mib']>=6144 else 'cpu';real_fit,real_hold=inp.target_images(); fit_hashes={sha(x.tobytes()) for x in real_fit.numpy()}; ref=real_hold[np.random.default_rng(9321).choice(len(real_hold),512,replace=False)].numpy();u=low_grid(ref); self_u=distances(u,u)
    # 24 個不同診斷影格；只選能在兩處完整注入同劑量的官方正常背景，不使用任何測試圖或 D 排名。
    chosen=[];frames=set();sites={'center':(40,64),'near_edge':(68,108)}; templates={k:pattern(k) for k in ('one_side','two_sides','broken_ring','glare')}
    for row in inp.ordered([x for x in rows if x['split']=='dev' and x['source']=='official' and x['label']=='solar_panel'],'label-semantic-position-v1'):
        if row['frame'] in frames:continue
        x=bank.pixels(row,'s61'); ok=True
        for cx,cy in sites.values():
            w=x[cy-8:cy+9,cx-8:cx+9].astype('int16')
            if w.min()<35 or w.max()>215:ok=False;break
        if ok:chosen.append(x);frames.add(row['frame'])
        if len(chosen)==24:break
    need(len(chosen)==24,'insufficient matched controls');report={'n_requests':len(plan),'roles':fr['roles'],'ledger_sha256':fr['ledger_sha256'],'requests_sha256':fr['requests_sha256'],'arms':{},'probe_backgrounds':len(chosen),'device':dev}; outputs={};pre=[]
    for q in plan:pre.append(bank.pixels(by[q['prelabel']['id']],q['source_view']))
    pre=np.stack(pre); take=np.array([q['role']=='staged_train' for q in plan]);a=low_grid(pre[take]);report['unrefined_broad_distance']=float(2*distances(a,u)-distances(a,a)-self_u)
    for arm in ('control','feedback'):
        d=A/arm;h=read(d/'DONE.json');need(h==done['arms'][arm] and all(sha((d/k).read_bytes())==v for k,v in h.items()),'invalid terminal artifacts');m=read(d/'metrics.json');g=net.LabelGenerator().to(dev).eval(); w=torch.load(d/'generator.pt',map_location='cpu',weights_only=True);g.load_state_dict(w);need(all(torch.isfinite(t).all().item() for t in w.values()),'nonfinite weight');del w
        with np.load(d/'styles.npz',allow_pickle=False) as z:style=tuple(torch.from_numpy(z[k]).to(dev) for k in ('cuts','detail','table'))
        images=np.load(d/'images.npy',allow_pickle=False);exact=sum(sha(x.tobytes()) in fit_hashes for x in images);need(exact==0,'an output exactly duplicates a target training crop');outputs[arm]=images; recs=[json.loads(l) for l in (d/'image_labels.jsonl').read_bytes().splitlines()];need(len(plan)==len(images)==len(recs),'missing image or label')
        @torch.inference_mode()
        def generate(x,ys,ts,roi,valid,st=None):
            xx=old.to_img(torch.from_numpy(np.asarray(x)).to(dev)); cc=old.style_for(old.summary(old.bands(xx)),style) if st is None else st; return (g(xx,cc,torch.tensor(ys,device=dev),torch.tensor(ts,device=dev),old.to_img(torch.from_numpy(roi).to(dev)),torch.tensor(valid,dtype=torch.bool,device=dev))[:,0]*255).round().byte().cpu().numpy()
        # 一筆先確認正式權重重載可用，再檢全檔；CPU/CUDA 的 8-bit 邊界另外列出。
        replay=[];coarse_axis=[];fine_axis=[];fine_examples=[]
        for j in range(0,len(plan),8):
            pack=plan[j:j+8]; rr0=[by[q['prelabel']['id']] for q in pack];ys,ts=zip(*[net.tags(x['label'],x['subtype']) for x in rr0]);roi=np.stack([bank.roi(x)[0] for x in rr0]);va=[bank.roi(x)[1] for x in rr0]
            if j==0:generate(pre[:1],ys[:1],ts[:1],roi[:1],va[:1]);
            xraw=pre[j:j+len(pack)];im=generate(xraw,ys,ts,roi,va);replay.append(im)
            un=[0]*len(ys); c0=generate(xraw,[0]*len(ys),un,roi,va); c1=generate(xraw,[1]*len(ys),un,roi,va);coarse_axis.extend(np.abs(c1.astype(float)-c0).mean((1,2)).tolist())
            alt=[next((k for k,p0 in enumerate(net.PARENT) if p0==y0 and k!=t0),t0) if t0 else 0 for y0,t0 in zip(ys,ts,strict=True)];ft=generate(xraw,ys,alt,roi,va)
            for jj,t0 in enumerate(ts):
                if t0: fine_axis.append(float(np.abs(im[jj].astype(float)-ft[jj]).mean()));fine_examples.append(pack[jj]['prelabel']['id'])
            for i,(q,r0) in enumerate(zip(pack,rr0,strict=True),j):
                v=recs[i];need(all(v[k]==val for k,val in q.items()) and inp.rowlabel(r0)==v['prelabel'] and sha(inp.enc(v['prelabel']))==v['label_hash'] and v['image_index']==i and v['image_sha256']==sha(images[i].tobytes()) and not v['human_approved'] and not v['downstream_released'],'image/source/class not aligned')
        diff=np.abs(np.concatenate(replay).astype('int16')-images.astype('int16'));need(diff.max()<=1 and np.mean(diff!=0)<.005 and np.array_equal(images[pre<=8],pre[pre<=8]),'pixel replay/black mismatch')
        # 同一背景、相同條件／相同位置提示的 with vs without，避免把「看到題目就變亮」當成保留來源證據。
        pstats={}
        with torch.inference_mode():
            for kind,patt in templates.items():
                cl=0 if kind=='glare' else 1; t=net.TYPES.index(kind)
                for site,(cx,cy) in sites.items():
                    sc=[];off=[];k=patt.astype(float)-patt.mean();den=(k*patt).sum()
                    for start in range(0,len(chosen),8):
                        x=np.stack(chosen[start:start+8]); changed=x.astype('int16');changed[:,cy-8:cy+9,cx-8:cx+9]+=patt;need(changed.min()>=0 and changed.max()<=255,'clipped diagnostic'); masks=np.zeros_like(x);masks[:,cy-8:cy+9,cx-8:cx+9]=(patt!=0)*255
                        st=old.style_for(old.summary(old.bands(old.to_img(torch.from_numpy(x).to(dev)))),style); ar0=generate(x,[cl]*len(x),[t]*len(x),masks,[True]*len(x),st);ar1=generate(changed.astype('uint8'),[cl]*len(x),[t]*len(x),masks,[True]*len(x),st); delta=ar1.astype(float)-ar0
                        sc+=list((delta[:,cy-8:cy+9,cx-8:cx+9]*k).sum((1,2))/den); separated=delta.copy();separated[:,max(0,cy-12):min(128,cy+13),max(0,cx-12):min(80,cx+13)]=0;off+=list(np.quantile(np.abs(separated).reshape(len(x),-1),.99,axis=1))
                    pstats[kind+'/'+site]={'median_same_pattern_gain':float(np.median(sc)),'median_outside_p99_gray':float(np.median(off))}
        judge=read(d/'critic_dev.json'); a=low_grid(images[take]);report['arms'][arm]={'generator_sha256':h['generator.pt'],'paired_images_sha256':h['images.npy'],'labels_sha256':h['image_labels.jsonl'],'n_pairs_checked':len(images),'exact_target_training_pixel_duplicates':exact,'device_replay_max':int(diff.max()),'replay_pixel_difference_fraction':float(np.mean(diff!=0)),'initial':m['initial'],'fit_ids':m['train_ids'],'schedule_sha256':m['schedule_sha256'],'condition_effect':m['fixed_input_condition_change_gray'],'semantic_gradient':m['semantic_gradient'],'semantic_official':{view:judge[view]['official'] for view in ('native','s61')},'semantic_synth_by_type':judge['s61']['synthetic_type_known'],'synthetic_probe':pstats,'broad_appearance_distance':float(2*distances(a,u)-distances(a,a)-self_u)}
        def arstats(v):return {'n':len(v),'n_changed':sum(x>0 for x in v),'median_mae_gray':float(np.median(v)),'min_mae_gray':float(min(v)),'max_mae_gray':float(max(v))}
        report['arms'][arm]['single_axis_conditions']={'coarse_both_unknown_type':arstats(coarse_axis),'fine_same_coarse':arstats(fine_axis),'coarse_per_output_mae':coarse_axis,'fine_per_known_source':dict(zip(fine_examples,fine_axis,strict=True))}
        # 同一照明／背景影格內，已知模擬熱點對它的正常伴例；不是把兩塊不同的板說成同一片。
        dr=net.Judges().to(dev).eval();dr.load_state_dict(torch.load(d/'judges.pt',map_location='cpu',weights_only=True));devrows=[rr0 for rr0 in rows if rr0['split']=='dev' and rr0['source']=='synthetic' and not bank.roi(rr0)[2]];dec={}
        with torch.inference_mode():
            for k0 in range(0,len(devrows),16):
                batch=devrows[k0:k0+16];pix=np.stack([bank.pixels(rr0,'s61') for rr0 in batch]);glo,enh,fl,_=dr.semantic(old.to_img(torch.from_numpy(pix).to(dev)));v=glo[:,1]-glo[:,0];w0=enh[:,1]-enh[:,0]
                for rr0,l,h0,fv in zip(batch,v.cpu().tolist(),w0.cpu().tolist(),fl.cpu().numpy(),strict=True):dec[(rr0['store'],rr0['idx'])]=(rr0,l,h0,fv)
        joint={};yp=[];yn=[]; idx1=net.TYPES.index('one_side');idx2=net.TYPES.index('two_sides')
        for (store0,ix),(rr0,l,h0,fv) in dec.items():
            if rr0['label']!='hotspot' or rr0['subtype'] not in ('ring','one_side','two_sides','broken_ring','region_cell'): continue
            alt0=dec.get((store0,ix+(1 if store0=='base' else -1)))
            if alt0 is None:continue
            rn,ln,hn,_=alt0;need(rn['label']=='solar_panel' and rn['frame']==rr0['frame'],'incorrect matched source pair')
            z=joint.setdefault(rr0['subtype'],[0,0.,0.]);z[0]+=1;z[1]+=(l>ln)+.5*(l==ln);z[2]+=(h0>hn)+.5*(h0==hn)
            if rr0['subtype'] in ('one_side','two_sides'):(yp if rr0['subtype']=='two_sides' else yn).append(float(fv[idx2]-fv[idx1]))
        report['arms'][arm]['matched_source_pair_n_whole_localwins']=joint;report['arms'][arm]['one_vs_two_sides_auc']={'n_two':len(yp),'n_one':len(yn),'auc':train.auc(yp,yn)}
        del dr
    r0,r1=report['arms']['control'],report['arms']['feedback'];need(all(r0[k]==r1[k] for k in ('initial','fit_ids','schedule_sha256')),'arms not comparable');report['paired_control_feedback_mean_abs_gray']=float(np.abs(outputs['control'].astype(float)-outputs['feedback']).mean());report['approval']='pending';report['scope']='preview/evidence only; critic scores and types are not official test truth';out=A/'paired_audit.json';inp.newfile(out,inp.enc(report))
    for arm,v in report['arms'].items():
        print(json.dumps({'arm':arm,'pairs':v['n_pairs_checked'],'pixel_replay_max':v['device_replay_max'],'fraction_different':v['replay_pixel_difference_fraction'],'native_official':v['semantic_official']['native']['all'],'s61_official':v['semantic_official']['s61']['all'],'fine_type':v['semantic_synth_by_type'],'broad_distance':v['broad_appearance_distance'],'shape_probe':v['synthetic_probe'],'condition_effect':v['condition_effect']},ensure_ascii=False),flush=True)
    print('audit',sha(out.read_bytes()),'mean A/B output change',report['paired_control_feedback_mean_abs_gray'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--release',required=True);audit(p.parse_args().release)
