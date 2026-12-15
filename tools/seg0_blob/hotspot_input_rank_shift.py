"""#208 事後定位：固定精修版分類器，以同一組其他官方正常觀測作尺，比精修前後的相對名次。
只讀三個航次的留出分數，不用這份診斷的門檻挑測試個體。
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np


def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def percentiles(values, ref):
    ref=np.sort(ref)
    if not len(ref):
        raise ValueError('empty reference')
    return (np.searchsorted(ref,values,'left')+np.searchsorted(ref,values,'right'))/(2*len(ref))


def run(root):
    a=root/'runs/synth_keep/aicup_synth/arm2b_2fganall'
    with (root/'data/derived/crops_rect/manifest_IR.csv').open(encoding='utf-8-sig',newline='') as f:
        man=list(csv.DictReader(f))
    panel=load(root/'code_releases/vlmhn-5bd76ec/v3b_stage1_out.json')['train']
    hard={(r[2],int(r[3])) for r in panel if r[1]=='normal' and r[5]>=0}
    for fold in (2,3,4):
        g=f'G{fold:02d}'; rows=[r for r in man if r['group']==g and int(r['obj'])%2==0 and r['label'] in ('hotspot','solar_panel')]
        keys=[(r['key'],int(r['obj'])) for r in rows]; hot=np.array([r['label']=='hotspot' for r in rows])
        difficult=np.array([not h and (k,i//2) in hard for (k,i),h in zip(keys,hot,strict=True)]); ref=~(hot|difficult)
        result={'flight':g,'n':[int(m.sum()) for m in (hot,difficult,ref)],'seeds':[]}
        for seed in range(3):
            pr=[]
            for form in ('s61','s61gan'):
                d=load(a/f'arm2b_G{fold}_s{seed}_{form}.json')
                mp={(k,int(row['obj'])):float(row['lp_cls'][1]) for k,lst in d.items() for row in lst if int(row['obj'])%2==0}
                v=np.array([mp[ki] for ki in keys]); assert np.all(np.isfinite(v))
                pr.append(percentiles(v,v[ref]))
            # 一對一比較同一列在兩種成像中相對於各自同一批參考板的位置，不是比較兩個未校準的 logit。
            s={}
            for name,mask in [('hot',hot),('difficult_normal',difficult)]:
                u,w=pr[0][mask],pr[1][mask]
                s[name]={'mean_rank_delta':round(float(np.mean(w-u)),4),'above_q_before_after':[[int((u>=q).sum()),int((w>=q).sum())] for q in (.9,.95,.99)]}
            result['seeds'].append(s)
        print(json.dumps(result),flush=True)


if __name__=='__main__':
    run(Path(sys.executable).parents[2])
