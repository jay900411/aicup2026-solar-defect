#!/usr/bin/env python3
"""三折完成後，用相同原圖物件比較固定政策；不是官方端到端分數。

不在保留資料搜尋門檻。adapter 固定 0.5；另以非保留群組校準原始 IR VLM 作對照。
CNN 的原圖/jitter obj 與 VLM 的物理 obj 先嚴格對齊。
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE)); sys.path.insert(0,str(HERE.parent/'src'))
from spkit.data.splits import FOLDS,load_groups
from spkit.vlm_eval_guard import align_original_scores,fit_group_threshold
from train_vlm_adapter import MODEL,REVISION


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    import numpy as np
    from sklearn.metrics import roc_auc_score,average_precision_score
    used={}
    def record(path): used[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    def load(path):
        record(path)
        return json.loads(path.read_text(encoding='utf-8'))
    def array(path):
        record(path); x=np.load(path,allow_pickle=False)
        if not np.isfinite(x).all() or np.any(x<0) or np.any(x>1): raise ValueError(f'invalid scores: {path}')
        return x
    state=load(a.run/'status.json')
    if state.get('status')!='completed': raise ValueError('three-fold research has not completed')
    groups_path=a.root/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'
    record(groups_path); groups=load_groups(str(groups_path))
    base_rows={
        'EO':load(a.root/'runs/vlm_probe/EO_full/rows_zeroshot.json'),
        'IR':load(a.run/'frozen_gt_IR_all/rows_IR.json')}
    base_scores={
        'EO':array(a.root/'runs/vlm_probe/EO_full/zs.npy'),
        'IR':array(a.run/'frozen_gt_IR_all/scores_IR.npy')}
    ir_base_meta=load(a.run/'frozen_gt_IR_all/evaluation.json')
    if ir_base_meta['model']!=MODEL or ir_base_meta['revision']!=REVISION or ir_base_meta['adapter'] is not None:
        raise ValueError('IR reference is not the frozen base model')
    for mod in base_rows:
        if base_scores[mod].shape!=(len(base_rows[mod]),): raise ValueError('reference row/score mismatch')
    def counts(y,pred):
        tp=int((y&pred).sum()); fp=int((~y&pred).sum()); fn=int((y&~pred).sum()); tn=int((~y&~pred).sum())
        return {'tp':tp,'fp':fp,'fn':fn,'tn':tn,
                'precision':tp/(tp+fp) if tp+fp else None,
                'recall':tp/(tp+fn) if tp+fn else None,
                'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}
    def ranking(y,p):
        return {'auc':float(roc_auc_score(y,p)) if y.any() and (~y).any() else None,
                'ap':float(average_precision_score(y,p)) if y.any() else None}
    def top1(rows,p):
        winners={}
        for i,row in enumerate(rows):
            key=row['key']; order=(float(p[i]),-int(row['obj']))
            if key not in winners or order>winners[key][0]: winners[key]=(order,i)
        selected=np.zeros(len(rows),dtype=bool)
        for _,i in winners.values(): selected[i]=p[i]>=.05
        return selected
    reports={}; pooled={m:{} for m in ('EO','IR')}; seen=set()
    for fold in ('A','B','C'):
        held=set(FOLDS[fold]); reports[fold]={}
        ev=a.run/f'adapter_gt_{fold}'
        meta=load(ev/'evaluation.json')
        training=load(a.run/f'train_{fold}/training_manifest.json')
        expected_adapter=(a.run/f'train_{fold}/adapter').resolve()
        if meta['model']!=MODEL or meta['revision']!=REVISION or Path(meta['adapter']).resolve()!=expected_adapter:
            raise ValueError('adapter model identity mismatch')
        if meta['fold']!=fold or set(meta['evaluation_groups'])!=held:
            raise ValueError('evaluation group mismatch')
        if training['fold']!=fold or training['smoke_only'] or not training.get('completed_steps'):
            raise ValueError('training was not completed for this fold')
        if held & set(training['training_groups']) or set(training['held_out_groups'])!=held:
            raise ValueError('training group leakage')
        if any(meta[k]!=training[k] for k in ('model','revision','ctx','size','prompts')):
            raise ValueError('training and evaluation preprocessing differ')
        if any(meta[k]!=ir_base_meta[k] for k in ('model','revision','ctx','size','prompts')):
            raise ValueError('frozen IR and adapter preprocessing differ')
        calibration=fit_group_threshold([r['label']=='hotspot' for r in base_rows['IR']],base_scores['IR'],
                                        [groups[Path(r['key']).stem] for r in base_rows['IR']],held)
        for mod in ('EO','IR'):
            rows=load(ev/f'rows_{mod}.json'); p=array(ev/f'scores_{mod}.npy')
            if p.shape!=(len(rows),): raise ValueError('adapter row/score mismatch')
            if {groups[Path(r['key']).stem] for r in rows}!=held:
                raise ValueError('row groups do not match fold')
            for row in rows:
                ident=(row['key'],int(row['obj']))
                if ident in seen: raise ValueError('object appears in multiple folds')
                seen.add(ident)
            ids=[i for i,row in enumerate(base_rows[mod]) if groups[Path(row['key']).stem] in held]
            ref=[base_rows[mod][i] for i in ids]; raw=base_scores[mod][ids]
            frozen=np.asarray(align_original_scores(rows,ref,raw,manifest_indices=mod=='EO'))
            # 對自己也驗證一次，拒絕重複物件或非有限分數。
            align_original_scores(rows,rows,p)
            y=np.asarray([row['label']==('crack' if mod=='EO' else 'hotspot') for row in rows])
            policies={'frozen_at_05':frozen>=.5,'adapter_at_05':p>=.5}
            extra={}
            if mod=='EO':
                policies['frozen_at_005_top1']=top1(rows,frozen)
            else:
                cnn_dir=a.root/'runs/gcv/gcv_ir_noctx_ep'/f'IR_{fold}'
                cnn_rows=load(cnn_dir/'val_rows.json')['rows']
                cnn_matrix=array(cnn_dir/'val_probs_cls_ep12.npy')
                if cnn_matrix.shape!=(len(cnn_rows),3): raise ValueError('CNN probability shape differs')
                cnn=np.asarray(align_original_scores(rows,cnn_rows,cnn_matrix[:,1],manifest_indices=True))
                policies.update(cnn_at_005=cnn>=.05,cnn_or_frozen=(cnn>=.05)|(frozen>=.5),cnn_or_adapter=(cnn>=.05)|(p>=.5),
                                frozen_calibrated=frozen>=calibration['threshold'],
                                cnn_or_frozen_calibrated=(cnn>=.05)|(frozen>=calibration['threshold']))
                add=(cnn<.05)&(p>=.5)
                extra={'added_over_cnn':{'tp':int((add&y).sum()),'fp':int((add&~y).sum())},'cnn_ranking':ranking(y,cnn),
                       'frozen_training_calibration':calibration}
            result={'rows':len(rows),'positive':int(y.sum()),'frozen_ranking':ranking(y,frozen),'adapter_ranking':ranking(y,p),
                    'policies':{name:counts(y,mask) for name,mask in policies.items()},**extra}
            reports[fold][mod]=result
            for name,mask in policies.items():
                pooled[mod].setdefault(name,[]).append((y,mask))
            print('[comparison]',fold,mod,json.dumps(result,ensure_ascii=False),flush=True)
    aggregate={mod:{name:counts(np.concatenate([v[0] for v in parts]),np.concatenate([v[1] for v in parts])) for name,parts in policies.items()} for mod,policies in pooled.items()}
    payload={'status':'comparison_completed','model':MODEL,'revision':REVISION,'folds':reports,'pooled':aggregate,
             'limitations':['All rows are original GT-derived crops; these are classification counts, not kit TIoU or submission scores.',
                            'CNN IR cached validation used its legacy EO scalar path; the earlier zero intervention did not change the fixed-threshold confusion matrices.',
                            'EO frozen scores come from the prior full training cache, whose native model provenance was incomplete; no new test scores are used here.',
                            'C-fold IR has only seven annotated positives; repeated images are not independent physical defects.'],
             'policy_definitions':{'frozen_at_05':'frozen P(yes|yes,no) >= 0.5','adapter_at_05':'adapter P(yes|yes,no) >= 0.5',
                                   'frozen_at_005_top1':'frozen EO >= 0.05, at most one per image','cnn_at_005':'CNN hotspot probability >= 0.05',
                                   'frozen_calibrated':'frozen IR threshold fitted only on non-heldout groups'},
             'input_sha256':used}
    a.out.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print('[pooled]',json.dumps(aggregate,ensure_ascii=False),flush=True)


if __name__=='__main__': main()
