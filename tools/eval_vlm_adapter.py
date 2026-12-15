#!/usr/bin/env python3
"""在訓練保留群組評估同一 Qwen3-VL-8B 基底／adapter，不讀測試集。

預設使用 GT 衍生矩形，只能稱分類診斷。給 --det-eo/--det-ir 則直接對實際偵測框輸出 pdet，供端到端評分。
"""
import argparse
import collections
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent/'src'))
from spkit.data.splits import FOLDS, load_groups
from train_vlm_adapter import MODEL, REVISION


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--fold',choices=('A','B','C','ALL'),required=True)
    ap.add_argument('--adapter',type=Path); ap.add_argument('--allow-smoke',action='store_true')
    ap.add_argument('--mods',default='EO,IR'); ap.add_argument('--bs',type=int,default=8)
    ap.add_argument('--det-eo',type=Path); ap.add_argument('--det-ir',type=Path)
    a=ap.parse_args()
    if a.bs<1: raise ValueError('batch size must be positive')
    mods=a.mods.split(',')
    if not mods or any(m not in ('EO','IR') for m in mods) or len(set(mods))!=len(mods):
        raise ValueError('invalid modalities')
    a.out.mkdir(parents=True,exist_ok=False)
    os.environ.update(HF_HOME=str(a.root/'cache/hf'),TORCH_HOME=str(a.root/'cache/torch'),HF_HUB_OFFLINE='1',
                      TEMP=str(a.root/'cache/tmp'),TMP=str(a.root/'cache/tmp'))
    libs=a.root/'envs/vlm_adapter_libs_0171'
    sys.path.insert(0,str(libs))
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    from sklearn.metrics import roc_auc_score,average_precision_score
    import vlm_probe as vp
    groups=load_groups(str(a.root/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
    held=set(groups.values()) if a.fold=='ALL' else set(FOLDS[a.fold])
    adapter_meta=None
    if a.adapter:
        adapter_meta=json.loads((a.adapter.parent/'training_manifest.json').read_text(encoding='utf-8'))
        if adapter_meta['model']!=MODEL or adapter_meta['revision']!=REVISION:
            raise ValueError('adapter base model mismatch')
        if set(adapter_meta['training_groups']) & held:
            raise ValueError('adapter has seen an evaluation group')
        if adapter_meta['smoke_only'] and not a.allow_smoke:
            raise ValueError('smoke adapter cannot be used for a full result')
    proc=AutoProcessor.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
    proc.tokenizer.padding_side='left'
    model=Qwen3VLForConditionalGeneration.from_pretrained(MODEL,revision=REVISION,local_files_only=True,
                                                        dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    if a.adapter:
        from peft import PeftModel
        model=PeftModel.from_pretrained(model,a.adapter,is_trainable=False).eval()
    yes=proc.tokenizer.encode('是',add_special_tokens=False); no=proc.tokenizer.encode('否',add_special_tokens=False)
    if len(yes)!=1 or len(no)!=1: raise ValueError('yes/no tokenization mismatch')
    manifest={'model':MODEL,'revision':REVISION,'adapter':str(a.adapter) if a.adapter else None,
              'fold':a.fold,'evaluation_groups':sorted(held),'ctx':2.0,'size':448,'prompts':vp.PROMPT,
              'created_at':datetime.datetime.now().isoformat(),'results':{}}
    (a.out/'status.json').write_text(json.dumps({'phase':'running'}),encoding='utf-8')
    for mod in mods:
        pred_path=a.det_eo if mod=='EO' else a.det_ir
        if pred_path:
            raw=pred_path.read_bytes(); pred=json.loads(raw)['pred']; rows=[]
            for key,objs in pred.items():
                if not key.startswith(f'train/{mod}/image/'):
                    raise ValueError('evaluation only accepts training image keys')
                frame=Path(key).stem
                if frame not in groups or groups[frame] not in held:
                    raise ValueError('detector key is outside heldout groups')
                for i,obj in enumerate(objs):
                    rows.append({'key':key,'frame':frame,'group':groups[frame],'obj':i,'label':'','quad':obj['points']})
            expected_frames={f for f,g in groups.items() if g in held}
            if {Path(k).stem for k in pred}!=expected_frames:
                raise ValueError('detector file lacks heldout images, including empty images')
            metadata={'geometry':'detector predictions; detector training provenance must be separately verified',
                      'det_path':str(pred_path),'det_sha256':hashlib.sha256(raw).hexdigest()}
            empty_keys=[key for key,objs in pred.items() if not objs]
        else:
            rows=[dict(r,source_obj=int(r['obj']),obj=int(r['obj'])//2) for r in vp.load_rows(str(a.root),mod) if r['group'] in held]
            metadata={'geometry':'GT-derived rectangles: classification diagnostic, not end-to-end score'}
            empty_keys=[]
        if not rows: raise ValueError('empty evaluation rows')
        scores=np.full(len(rows),np.nan,dtype=np.float32); token_mass=np.full(len(rows),np.nan,dtype=np.float32)
        by_key=collections.defaultdict(list)
        for i,row in enumerate(rows): by_key[row['key']].append(i)
        batch=[]; done=0; started=time.time()
        def flush(items):
            nonlocal done
            ims=[im for _,im in items]
            msgs=[[{'role':'user','content':[{'type':'image'},{'type':'text','text':vp.PROMPT[mod]}]}] for _ in ims]
            texts=[proc.apply_chat_template(m,tokenize=False,add_generation_prompt=True) for m in msgs]
            enc=proc(text=texts,images=ims,return_tensors='pt',padding=True)
            enc={k:v.cuda() for k,v in enc.items()}
            with torch.inference_mode():
                logits=model(**enc,use_cache=False,logits_to_keep=1).logits[:,-1,:].float()
            p=logits[:,[yes[0],no[0]]].softmax(-1)[:,0].cpu().numpy()
            mass=logits.softmax(-1)[:,[yes[0],no[0]]].sum(-1).cpu().numpy()
            for j,(index,_) in enumerate(items): scores[index]=p[j]; token_mass[index]=mass[j]
            done+=len(items)
            if done%400==0 or done==len(rows):
                progress={'phase':'evaluating','mod':mod,'done':done,'total':len(rows),'seconds':round(time.time()-started,1)}
                print('[adapter-eval]',json.dumps(progress),flush=True)
                temporary=a.out/'status.pending.json'; temporary.write_text(json.dumps(progress),encoding='utf-8'); temporary.replace(a.out/'status.json')
        for key,ids in by_key.items():
            path=a.root/'data/train/9_16_train_set'/Path(key)
            image=cv2.imread(str(path),cv2.IMREAD_COLOR)
            if image is None: raise FileNotFoundError(path)
            for i in ids:
                cut=vp.crop(image,rows[i]['quad'],2.0,448)
                batch.append((i,Image.fromarray(cv2.cvtColor(cut,cv2.COLOR_BGR2RGB))))
                if len(batch)==a.bs: flush(batch); batch=[]
        if batch: flush(batch)
        if not np.isfinite(scores).all(): raise FloatingPointError('missing or nonfinite evaluation scores')
        np.save(a.out/f'scores_{mod}.npy',scores,allow_pickle=False)
        (a.out/f'rows_{mod}.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8')
        pdet={key:[] for key in empty_keys}
        for row,p in zip(rows,scores): pdet.setdefault(row['key'],[]).append({'obj':int(row['obj']),'p_det':float(p)})
        (a.out/f'pdet_{mod.lower()}.json').write_text(json.dumps(pdet,allow_nan=False),encoding='utf-8')
        result={'rows':len(rows),'seconds':time.time()-started,'token_mass_min':float(token_mass.min()),**metadata}
        if not pred_path:
            y=np.asarray([row['label']==vp.ANOM[mod] for row in rows]); result['positive']=int(y.sum())
            if y.any() and (~y).any(): result.update(auc=float(roc_auc_score(y,scores)),ap=float(average_precision_score(y,scores)))
            for threshold in (.05,.5):
                yes_mask=scores>=threshold; tp=int((yes_mask&y).sum()); fp=int((yes_mask&~y).sum()); fn=int((~yes_mask&y).sum())
                result[str(threshold)]={'tp':tp,'fp':fp,'fn':fn,'f1':2*tp/max(2*tp+fp+fn,1)}
        manifest['results'][mod]=result
        print('[adapter-eval-result]',mod,json.dumps(result,ensure_ascii=False),flush=True)
    (a.out/'evaluation.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (a.out/'status.json').write_text(json.dumps({'phase':'completed','results':manifest['results']},ensure_ascii=False),encoding='utf-8')


if __name__=='__main__': main()
