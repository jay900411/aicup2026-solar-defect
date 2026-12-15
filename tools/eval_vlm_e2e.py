#!/usr/bin/env python3
"""G04 實際保留偵測框：CNN、原始 VLM、微調 VLM 的完整定位與文字比較。
使用官方公式的本地實作及真實 BERTScore，不以分類 F1 或文字代理代替。
"""
import argparse, copy, hashlib, json, os
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent/'src'))
from spkit.assemble import assemble
from spkit.data.labelme import load_train_gt
from spkit.data.splits import load_groups,fold_frames
from spkit.eval.kit_metric import evaluate,BertScoreScorer
from spkit.text.reason_rules import reason_category
from spkit.vlm_submission import select_topk_scores,select_mixed_vlm_scores
from spkit.vlm_eval_guard import validate_evaluation_sources
from train_vlm_adapter import MODEL, REVISION


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,required=True); ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--frozen',type=Path,required=True); ap.add_argument('--adapter',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--validate-only',action='store_true',help='只核對來源，不載入 BERT、不使用 GPU')
    ap.add_argument('--text-device',default='cuda',choices=('cuda','cpu'))
    a=ap.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    os.environ.update(HF_HOME=str(a.root/'cache/hf'),HF_HUB_OFFLINE='1',TORCH_HOME=str(a.root/'cache/torch'))
    load=lambda p:json.loads(p.read_text(encoding='utf-8'))
    dets={m:load(a.data/f'det_{m.lower()}.json')['pred'] for m in ('EO','IR')}
    clss={m:load(a.data/f'cls_{m.lower()}.json') for m in ('EO','IR')}
    import vlm_probe as vp
    frozen_meta=load(a.frozen/'evaluation.json'); adapter_meta=load(a.adapter/'evaluation.json')
    adapter_path=Path(adapter_meta.get('adapter','')).resolve()
    if not adapter_meta.get('adapter') or not adapter_path.is_relative_to((a.root/'runs').resolve()):
        raise ValueError('adapter identity is missing or outside the project runs')
    training_meta=load(adapter_path.parent/'training_manifest.json')
    hashes={m:hashlib.sha256((a.data/f'det_{m.lower()}.json').read_bytes()).hexdigest() for m in ('EO','IR')}
    expected={'model':MODEL,'revision':REVISION,'fold':'A','evaluation_groups':['G04'],'ctx':2.0,'size':448,'prompts':vp.PROMPT}
    validate_evaluation_sources(frozen=frozen_meta,adapted=adapter_meta,training=training_meta,
                                expected=expected,det_hashes=hashes,object_counts={m:sum(map(len,dets[m].values())) for m in ('EO','IR')})
    if a.validate_only:
        a.out.write_text(json.dumps({'status':'sources_validated','expected':expected,'det_sha256':hashes,'adapter':str(adapter_path)},ensure_ascii=False,indent=2),encoding='utf-8')
        print('[e2e-source-check] passed',flush=True)
        return
    g=load_groups(str(a.root/'data/supplement/SolarDefectDataset_supplement/train_groups.csv')); _,frames=fold_frames(g,'A')
    gt=load_train_gt(str(a.root/'data/train/9_16_train_set/train'),frames=frames,modalities=('EO','IR'))
    if set(gt)!=set(dets['EO'])|set(dets['IR']): raise ValueError('image coverage mismatch')
    sent=load(a.root/'data/derived/canonical_sentences.json')
    clusters=load(a.root/'data/derived/reason_clusters.json')
    refs={c:[x['text'] for x in clusters[c]['sentences']] for c in clusters}
    if a.text_device=='cpu':
        import torch
        torch.set_num_threads(4)
    scorer=BertScoreScorer(device=a.text_device)
    # 只有標準句，先建立所有句子/GT類別的真實 BERTScore，避免每個物件重算。
    pairs=[(sentence,refs[c]) for sentence in sent.values() for c in refs]
    scorer([p[0] for p in pairs],[p[1] for p in pairs])
    sources={name:{m:load(directory/f'pdet_{m.lower()}.json') for m in ('EO','IR')} for name,directory in (('frozen',a.frozen),('adapter',a.adapter))}
    configs=[('cnn',None,None),('frozen_eo_v6_policy','frozen','eo_top1'),
             ('frozen_joint_05','frozen','joint'),('adapter_joint_05','adapter','joint'),
             ('frozen_eo_adapter_ir','adapter','mixed')]
    results={}
    for name,source,policy in configs:
        pdet_eo=pdet_ir=None; t_eo=.5; rule_ir=clss['IR']
        if source:
            if policy=='eo_top1':
                pdet_eo=select_topk_scores(dets['EO'],sources[source]['EO'],.05,1); t_eo=.05
            else:
                if policy=='mixed':
                    pdet_eo,pdet_ir=select_mixed_vlm_scores(dets,sources); t_eo=.05
                else:
                    pdet_eo=select_topk_scores(dets['EO'],sources[source]['EO'],.5,max(1,max(map(len,dets['EO'].values()))))
                    pdet_ir=select_topk_scores(dets['IR'],sources[source]['IR'],.5,max(1,max(map(len,dets['IR'].values()))))
                # 聯合版本的成因規則使用 CNN 或 VLM 的高信心熱點；原始與adapter版本相同規則。
                rule_ir=copy.deepcopy(clss['IR'])
                for key,rows in rule_ir.items():
                    pp={r['obj']:r['p_det'] for r in pdet_ir.get(key,[])}
                    for row in rows:
                        hot=max(row['p_cls'][1],pp.get(int(row['obj']),0.0))
                        row['p_cls']=[1.0-hot,hot,0.0]
        pred=assemble(dets['EO'],clss['EO'],dets['IR'],clss['IR'],sent,thr_hot=.05,thr_crack=.5,
                      cat_mode='rule',round_coords=1,pdet_eo=pdet_eo,pdet_ir=pdet_ir,thr_det_crack=t_eo,thr_det_hot=.5,
                      rule_cls_ir=rule_ir,rule_thr_hot=.5)
        category=lambda k,o:reason_category(o['label'],o['reason']) if o['label'] in ('crack','hotspot') else None
        r=evaluate(gt,pred,keys=list(gt),gt_category=category,references=refs,text_scorer=scorer)
        results[name]={'score':r.score,'F1_TIoU':r.f1_tiou,'F1_TEXT':r.f1_text,'per_class':r.per_class,'text':r.text_detail}
        print('[e2e]',name,json.dumps(results[name],ensure_ascii=False),flush=True)
    payload={'fold':'A','protocol':'G04 model-training holdout with fixed historical geometry policy',
             'metric':'local implementation of official kit formulas; bert-base-chinese layer8 rescaled BERTScore',
             'limitation':'Geometry postprocessing was historically developed on project validation data; canonical sentences were fixed from the full training corpus. This compares held-out image-model behavior with those fixed policies, not untouched whole-pipeline generalization. B/C actual detector OOF evaluation is not covered.',
             'exploratory_variants':['frozen_eo_adapter_ir'],
             'source_check':{'det_sha256':hashes,'adapter':str(adapter_path),'model':MODEL,'revision':REVISION},
             'results':results}
    a.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__': main()
