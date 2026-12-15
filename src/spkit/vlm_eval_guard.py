"""在計算模型比較前驗證各分數檔宣告的模型、保留群組與輸入框來源。"""


def validate_evaluation_sources(*, frozen, adapted, training, expected, det_hashes, object_counts):
    fields=('model','revision','fold','evaluation_groups','ctx','size','prompts')
    for role,report in (('frozen',frozen),('adapter',adapted)):
        for name in fields:
            if name not in report or report[name]!=expected[name]:
                raise ValueError(f'{role} {name} does not match the evaluation contract')
        if role=='frozen' and report.get('adapter') is not None:
            raise ValueError('frozen source unexpectedly contains an adapter')
        if role=='adapter' and (not isinstance(report.get('adapter'),str) or not report['adapter']):
            raise ValueError('adapter source lacks its trained adapter identity')
        results=report.get('results',{})
        if set(results)!=set(det_hashes):
            raise ValueError(f'{role} modality set differs from detector inputs')
        for mod,expected_hash in det_hashes.items():
            if results[mod].get('det_sha256')!=expected_hash:
                raise ValueError(f'{role} {mod} det_sha256 differs; row indices cannot be trusted')
            if results[mod].get('rows')!=object_counts[mod]:
                raise ValueError(f'{role} {mod} object count differs from detector inputs')
    for name in ('model','revision','fold','ctx','size','prompts'):
        if training.get(name)!=expected[name]:
            raise ValueError(f'adapter training {name} does not match evaluation')
    if training.get('smoke_only') is not False:
        raise ValueError('smoke/unknown adapter is not a completed training run')
    steps=training.get('completed_steps')
    if type(steps) is not int or steps<=0:
        raise ValueError('adapter training is unfinished')
    held=set(expected['evaluation_groups'])
    if not held.issubset(set(training.get('held_out_groups',[]))):
        raise ValueError('training manifest does not declare these heldout groups')
    if not training.get('training_groups') or held & set(training['training_groups']):
        raise ValueError('adapter has seen an evaluation group')


def align_original_scores(reference_rows, comparison_rows, scores, *, manifest_indices=False):
    """依 key/物件 ID 對齊原圖分數；僅舊 crop manifest 明確指定時排除 jitter 並將 obj 除二。"""
    import math
    import numbers
    if len(comparison_rows)!=len(scores):
        raise ValueError('score and row counts differ')

    def identity(row):
        key=row.get('key',''); obj=row.get('obj')
        if not key.startswith(('train/EO/image/','train/IR/image/')):
            raise ValueError('only training image identities are allowed')
        if type(obj) is not int:
            if not isinstance(obj,str) or not obj.isascii() or not obj.isdigit():
                raise ValueError('object id must be a nonnegative integer')
            obj=int(obj)
        if obj<0: raise ValueError('negative object id')
        return key,obj

    indexed={}; seen=set()
    for row,p in zip(comparison_rows,scores):
        key,obj=identity(row)
        if (key,obj) in seen: raise ValueError('duplicate comparison row')
        seen.add((key,obj))
        if not isinstance(p,numbers.Real) or isinstance(p,bool) or not math.isfinite(p) or not 0<=p<=1:
            raise ValueError('invalid comparison score')
        if manifest_indices:
            if obj%2: continue
            obj//=2
        indexed[(key,obj)]=(row['label'],float(p))
    expected=[identity(row) for row in reference_rows]
    if len(expected)!=len(set(expected)) or set(expected)!=set(indexed):
        raise ValueError('missing, duplicate or extra original objects')
    aligned=[]
    for row,key in zip(reference_rows,expected):
        label,p=indexed[key]
        if row['label']!=label: raise ValueError('ground-truth labels differ after alignment')
        aligned.append(p)
    return aligned


def fit_group_threshold(labels, scores, groups, held_out_groups):
    """只在非保留群組選分類 F1 最大門檻；同分數整批處理，F1 同分取高門檻。"""
    import itertools
    import math
    import numbers
    if not (len(labels)==len(scores)==len(groups)):
        raise ValueError('calibration array lengths differ')
    held=set(held_out_groups); training=[]; used=set()
    for y,p,group in zip(labels,scores,groups):
        if not isinstance(group,str) or not group: raise ValueError('invalid calibration group')
        if group in held: continue
        if y not in (0,1) or not isinstance(p,numbers.Real) or isinstance(p,bool) or not math.isfinite(p) or not 0<=p<=1:
            raise ValueError('invalid training calibration label or score')
        training.append((float(p),bool(y))); used.add(group)
    positives=sum(y for _,y in training)
    if not training or not positives: raise ValueError('calibration training set needs positive examples')
    training.sort(key=lambda item:item[0],reverse=True)
    tp=fp=0; best=None; best_num=0; best_den=1
    for threshold,block in itertools.groupby(training,key=lambda item:item[0]):
        for _,y in block:
            tp+=int(y); fp+=int(not y)
        fn=positives-tp; numerator=2*tp; denominator=2*tp+fp+fn
        # 整數交叉相乘，避免浮點微差破壞「同分取高門檻」。
        if best is None or numerator*best_den>best_num*denominator:
            best={'threshold':threshold,'training_f1':numerator/denominator,
                  'training_tp':tp,'training_fp':fp,'training_fn':fn,
                  'training_groups':sorted(used),'training_rows':len(training)}
            best_num=numerator; best_den=denominator
    return best
