#!/usr/bin/env python3
"""準備 G04 保留航次的實際偵測框與 OOF 分類輸出，不在保留標註上挑後處理。
固定沿用 v3a 的幾何政策；此資料供原始/adapter VLM 同框比較。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'src'))
from spkit.data.splits import load_groups, fold_frames


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=False)
    root=a.root; code=HERE.parent
    os.environ.update(HF_HOME=str(root/'cache/hf'),TORCH_HOME=str(root/'cache/torch'),HF_HUB_OFFLINE='1',
                      YOLO_CONFIG_DIR=str(root/'cache/yolo'),TEMP=str(root/'cache/tmp'),TMP=str(root/'cache/tmp'))
    import numpy as np
    from spkit.data.ironbow import IronbowLUT
    from spkit.predict_obb import run_inference,to_pred
    groups_csv=root/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'
    groups=load_groups(str(groups_csv)); _,frames=fold_frames(groups,'A'); held=set(frames)
    train=root/'data/train/9_16_train_set/train'
    manifest={'fold':'A','held_out_groups':['G04'],'frames':len(frames),'geometry_policy':{'conf':.3,'snap':True,'small_frac':.2,'refine_eo':0.,'refine_ir':1.5},'sources':{}}
    for mod in ('EO','IR'):
        ds=root/'data/derived'/f'obb_{mod}_foldA'
        train_frames={p.stem.removesuffix('_ib') for p in (ds/'images/train').glob('*.jpg')}
        if not train_frames or held & train_frames or any(f not in groups for f in train_frames):
            raise ValueError('detector training split cannot be verified as G04-heldout')
        weights=root/'runs/det'/f'{mod.lower()}_foldA/weights/best.pt'
        lut=IronbowLUT.load(str(root/'data/derived/ironbow_lut.json')) if mod=='IR' else None
        paths=[str(train/mod/'image'/(f+'.jpg')) for f in frames]
        raw=run_inference(str(weights),paths,1280,lut,batch=8,conf=.05,iou=.6)
        raw={f'train/{mod}/image/{Path(p).name}':v for p,v in raw.items()}
        pred=to_pred(raw,.3,True,True,1.5 if mod=='IR' else 0.,False if mod=='IR' else True,.2)
        payload={'meta':{'weights':str(weights),'conf':.3,'snap':True,'refine':1.5 if mod=='IR' else 0.,'small_frac':.2,'imgsz':1280,'mod':mod,'selection':'fixed, not optimized on holdout'},
                 'pred':pred}
        path=a.out/f'det_{mod.lower()}.json'; path.write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False),encoding='utf-8')
        manifest['sources'][mod]={'weights':str(weights),'weights_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
                                  'training_groups':sorted({groups[f] for f in train_frames}),'det_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        print('[heldout-det]',mod,len(pred),sum(map(len,pred.values())),flush=True)
    def run(script,args):
        subprocess.run([sys.executable,'-I','-X','utf8',str(code/script)]+list(map(str,args)),check=True,cwd=code)
    for mod in ('EO','IR'):
        classifier=root/'runs/gcv'/('gcv_v1' if mod=='EO' else 'gcv_ir_noctx_ep')/f'{mod}_A/last.pt'
        vr=json.loads((classifier.parent/'val_rows.json').read_text(encoding='utf-8'))['rows']
        if {Path(row['key']).stem for row in vr} != held:
            raise ValueError('classifier validation metadata does not match heldout group A')
        extra=[] if mod=='EO' else ['--ironbow',root/'data/derived/ironbow_lut.json','--eo-pred',a.out/'eo_labels.json']
        run('tools/build_crops.py',['--pred',a.out/f'det_{mod.lower()}.json','--image-root',train.parent,'--mod',mod,'--out',a.out/f'crops_{mod.lower()}',*extra])
        run('src/spkit/classify_crops.py',['--weights',classifier,'--crops',a.out/f'crops_{mod.lower()}','--mod',mod,'--out',a.out/f'cls_{mod.lower()}.json'])
        manifest['sources'][mod]['classifier']=str(classifier)
        manifest['sources'][mod]['classifier_sha256']=hashlib.sha256(classifier.read_bytes()).hexdigest()
        if mod=='EO':
            det=json.loads((a.out/'det_eo.json').read_text(encoding='utf-8'))['pred']
            cls=json.loads((a.out/'cls_eo.json').read_text(encoding='utf-8'))
            labels={}
            for k,objs in det.items():
                p={int(row['obj']):row['p_cls'][2] for row in cls.get(k,[])}
                if set(p)!=set(range(len(objs))): raise ValueError('missing EO classifier probabilities')
                labels[k]=[{'label':'crack' if p[i]>=.5 else 'solar_panel'} for i in range(len(objs))]
            (a.out/'eo_labels.json').write_text(json.dumps(labels),encoding='utf-8')
    manifest['note']='Detector/model training excludes G04. Geometry settings were historically developed on project validation data, so this is a fixed-policy comparative validation, not an untouched final test.'
    (a.out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('[heldout-ready]',str(a.out),flush=True)


if __name__=='__main__': main()
