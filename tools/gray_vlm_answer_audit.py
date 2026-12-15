"""把已驗收的八份灰階留出分數，用實戰版的「是 > 否」重算。只讀官方訓練側，不載模型、不寫檔。

在正式資料環境設定 SP_ROOT，執行 python -I -B tools/gray_vlm_answer_audit.py。
輸出是錯誤診斷，不是要不要做實戰檔的關卡；也不是全量模型或比賽成績。
"""
import csv
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re

OLD = 'runs/research_20261203/vlm_gray_labels/study_v1'
NEW = OLD + '_recovery1'
REPORT = '6188e9df6295e3988d926b143cdd58522fc5e46d7cffe8d2426e36b50b63ccbc'
PLAN = 'cd45d320a07b46f21d6cbda24ae7a2e8965e399ad2c3d90859d7f1dc32180f73'


def need(ok, message):
    if not ok: raise ValueError(message)


def path(root, rel):
    p = root/rel
    need(p.is_relative_to(root) and p.resolve() == p, '資料來源不是指定的實際檔案')
    return p


def verified(root, rel, digest):
    data = path(root, rel).read_bytes()
    need(hashlib.sha256(data).hexdigest() == digest, '來源指紋不同：' + rel)
    return data


def tabulate(rows, truth):
    seen = set(); bins = defaultdict(list)
    for k, y, z in rows:
        need(k in truth and k not in seen and type(y) is int and y in (0,1) and y == truth[k][0], '錯誤、重複或標籤不符的留出物件')
        need(type(z) in (float,int) and math.isfinite(z), '非有限留出分數')
        seen.add(k); _, flight, fold, entity = truth[k]
        need((entity is not None) == bool(y), '實體編號與官方標籤不符')
        for group in [('all','all'), ('by_flight',flight), ('by_fold',str(fold))]:
            bins[group].append((y, z > 0, z == 0, entity))
    need(seen and seen == set(truth), '留出物件集合不完整')
    out = {'by_flight':{}, 'by_fold':{}}
    for (kind,key), records in sorted(bins.items()):
        cnt = Counter(); pos = Counter(); caught = Counter()
        for y, yes, tie, eid in records:
            cnt[('tp' if yes else 'fn') if y else ('fp' if yes else 'tn')] += 1
            if tie: cnt['hot_ties' if y else 'normal_ties'] += 1
            if y: pos[eid] += 1; caught[eid] += int(yes)
        r = {n:cnt[n] for n in ('tp','fn','fp','tn','hot_ties','normal_ties')}
        r.update(observations=len(records), entities=len(pos), predicted_hot=cnt['tp']+cnt['fp'],
                 entity_recall=float(sum(Fraction(caught[e], n) for e,n in pos.items())/len(pos)) if pos else None)
        if kind == 'all': out['all'] = r
        else: out[kind][key] = r
    return out


def read(root):
    report = json.loads(verified(root, NEW+'/comparison-recovery.json', REPORT))
    p = json.loads(verified(root, OLD+'/plan.json', PLAN)); dig = p['inputs_sha256']
    group_list = list(csv.DictReader(io.StringIO(verified(root,p['groups'],dig[p['groups']]).decode('utf-8-sig'))))
    groups = {r['frame_id'].strip():r['group'].strip() for r in group_list}
    split = json.loads(verified(root,p['split'],dig[p['split']])); entities = json.loads(verified(root,p['entities'],dig[p['entities']]))
    need(len(group_list)==len(groups)==1046 and set(groups)==set(split) and report['plan_sha256']==PLAN and report['test_scored'] is False, '錯誤的資料或驗收身分')
    truth = {}; per_fold = defaultdict(set)
    for fr,g in groups.items():
        need(re.fullmatch(r'train_[0-9]+',fr) and type(split[fr]) is int and split[fr] in (1,2,3,4), '不是官方訓練影格／折')
        doc = json.loads(path(root,f'data/train/9_16_train_set/train/IR/label/{fr}.json').read_bytes())
        for i,o in enumerate(doc['shapes']):
            if len(o['points']) < 3 or o['label'] not in ('hotspot','solar_panel'): continue
            k=f'train/IR/image/{fr}.jpg|{i}'; y=int(o['label']=='hotspot'); e=entities.get(f'{fr}|{i}')
            need((e is not None)==bool(y),'實體表與官方真值不符'); truth[k]=(y,g,split[fr],e); per_fold[split[fr]].add(k)
    need(len(truth)==26701 and sum(v[0] for v in truth.values())==len(entities)==444 and len(set(entities.values()))==57, '真值清單錯誤')
    prov=report['attempt_provenance']; expected={f'{m}_f{f}_s0' for f in (1,2,3,4) for m in ('direct','examples')}
    need(prov['original_attempt_success'] is False and set(prov['sources'])==set(report['inputs'])==expected, '不能用不完整或不同的八份結果')
    out={}
    for m in ('direct','examples'):
        rows=[]
        for f in (1,2,3,4):
            n=f'{m}_f{f}_s0'; src=(NEW if f==4 else OLD)+'/'+n
            need(prov['sources'][n]==src,'原件與補跑來源不符')
            v=json.loads(verified(root,src+'/result.json',report['inputs'][n]['result_sha256']))
            need(v['args']['question']==m and v['args']['fold']==f and not v['args']['test_gray'] and 'test_gray' not in v,'題型、折或輸出種類錯誤')
            need({row[0] for row in v['held']}==per_fold[f] and len(v['held'])==len(per_fold[f]),'逐折成員不符')
            rows.extend(v['held'])
        answer=tabulate(rows,truth)
        out[m]={'raw_answer_z_gt_0':answer, 'at_exactly_53_false_positives':
                {kind:{key:entry[key] for key in ('entity_recall','obs_recall','thresholds')} for kind,entry in report['readout'][m].items()}}
    return {'source_sha256':REPORT, 'training_holdouts_only':True, 'gates_field_candidate':False, 'arms':out}


if __name__=='__main__':
    need(bool(os.environ.get('SP_ROOT')), '需已授權的正式資料根目錄 SP_ROOT')
    print(json.dumps(read(Path(os.environ['SP_ROOT']).resolve()), ensure_ascii=False, allow_nan=False, indent=2))
