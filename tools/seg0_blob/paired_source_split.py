"""#208：為每個指定的 IR 航次建立一份獨立的來源隔離清單。只讀訓練資料，不啟動訓練。

資料主機既有環境：python -I -B paired_source_split.py --fold G01 --fold G02 --fold G03 --fold G04
預設只輸出摘要；--save 只可新建標準收據，不覆寫。--self-test 不需資料、第三方套件或 GPU。
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def identity(row):
    return tuple(row[k] for k in ('idx','key','obj','frame','group','label'))


def lineage(row, groups):
    parts=row['key'].split('/')
    if row['group']=='EXT':
        require(len(parts)==4 and parts[0]=='synth' and parts[2].isascii() and parts[2].isdigit() and bool(parts[3]), 'unknown synthetic key format')
        frame=parts[1]
        require(frame in groups, 'unknown synthetic donor frame')
        return 'synthetic', frame, groups[frame]
    frame=row['frame']
    require(frame in groups and groups[frame]==row['group'], 'wrong or unknown real flight')
    require(parts==['train','IR','image',frame+'.jpg'], 'unrecognised real key')
    return 'real', frame, groups[frame]


def split_one(refs, rows, fold):
    keep=[]; val=[]; dropped=Counter(); train_obs=Counter(); train_frames=set(); held_frames=set()
    for i,(kind,frame,g) in enumerate(refs):
        if g!=fold:
            keep.append(i); train_frames.add(frame); train_obs[kind]+=1
            continue
        dropped[kind]+=1; held_frames.add(frame)
        if kind=='real' and int(rows[i]['obj'])%2==0:
            val.append(i)
    require(keep and val and held_frames and not (train_frames & held_frames), 'empty fold or overlapping donor frames')
    require(len(keep)+sum(dropped.values())==len(rows) and sorted(set(keep))==keep, 'invalid source indices')
    require(sorted(set(val))==val and not set(keep).intersection(val), 'invalid evaluation indices')
    return {'fold':fold,'train_idx':keep,'eval_original_idx':val,'dropped_rows':dict(dropped),'kept_rows':dict(train_obs),
            'train_frames':len(train_frames),'held_frames':len(held_frames)}


def run(root, folds, save):
    import numpy as np
    d=root/'data/derived'; a=root/'runs/synth_keep/aicup_synth'
    gp=root/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'; g_rows=csv_rows(gp)
    groups={r['frame_id']:r['group'] for r in g_rows}; require(len(groups)==len(g_rows),'duplicate official frame')
    require(folds and len(set(folds))==len(folds) and set(folds)<=set(groups.values()), 'empty, duplicate or unknown fold request')
    folders=[a/'merged2f_s61',a/'merged2f_native',a/'merged2f_s61ganall',d/'crops_rect_simhe_s61']; hashes={}; shape={}
    rows=csv_rows(folders[0]/'manifest_IR.csv'); ids=[identity(r) for r in rows]; refs=[lineage(r,groups) for r in rows]
    require([int(r['idx']) for r in rows]==list(range(len(rows))), 'source indices do not match tensor rows')
    real_idx=[i for i,(kind,_,_) in enumerate(refs) if kind=='real']; real_ids=[ids[i] for i in real_idx]
    # eval_original_idx is usable in the official eval folder only if real entries are an identical prefix, without holes.
    require(real_idx==list(range(len(real_idx))), 'official rows are not an aligned prefix')
    for j,p in enumerate(folders):
        mp=p/'manifest_IR.csv'; there=csv_rows(mp) if j else rows
        require([identity(r) for r in there]==(ids if j<3 else real_ids), 'manifest identity mismatch: '+p.name)
        arr=np.load(p/'crops_IR.npy',mmap_mode='r',allow_pickle=False); require(arr.shape==(len(there),2,128,80) and arr.dtype==np.uint8,'array/manifest shape or dtype mismatch: '+p.name)
        hashes[p.name]=sha(mp.read_bytes()); shape[p.name]=list(arr.shape)
    require(hashes[folders[0].name]==hashes[folders[2].name] and read_json(folders[2]/'DONE_REFINE')['cfg']=='g1','not the approved g1 snapshot')
    official={}; flight_n=Counter(); flight_hot=Counter(); tracks=defaultdict(Counter)
    hot_tracks=read_json(root/'runs/research_20261125/hot_entities_gtidx.json')
    labels=root/'data/train/9_16_train_set/train/IR/label'
    for p in sorted(labels.glob('*.json')):
        f=p.stem; g=groups[f]
        for oi,obj in enumerate(read_json(p)['shapes']):
            official[f,2*oi]=obj['label']; flight_n[g]+=1
            if obj['label']=='hotspot':
                flight_hot[g]+=1; tracks[g][hot_tracks[f+'|'+str(oi)]]+=1
    real_original=[rows[i] for i in real_idx if int(rows[i]['obj'])%2==0]
    keyed={(r['frame'],int(r['obj'])):r['label'] for r in real_original}
    require(len(keyed)==len(real_original) and keyed==official,'source original keys/labels differ from official IR data')
    receipt={'format':'thermal-source-folds/1','row_id_fields':['idx','key','obj','frame','group','label'],
             'scope':'source eligibility only; prior full-pool refiner not clean, never initialise an isolated fold from it',
             'manifests_sha256':hashes,'arrays_shape':shape,'groups_sha256':sha(gp.read_bytes()),'folds':{}}
    print(json.dumps({'source_rows':len(rows),'aligned_real_rows':len(real_idx),'synthetic_rows':len(rows)-len(real_idx),
                      'official_original_obs':len(official),'official_hot_views':sum(flight_hot.values()),'manifest_hashes':hashes}),flush=True)
    for g in folds:
        f=split_one(refs,rows,g); require(len(f['eval_original_idx'])==flight_n[g], 'missing official evaluation rows')
        for field in ('train_idx','eval_original_idx'):
            f[field+'_sha256']=sha(json.dumps(f[field],separators=(',',':')).encode('ascii'))
        receipt['folds'][g]=f
        print(json.dumps({k:v for k,v in f.items() if k not in ('train_idx','eval_original_idx')}|{
            'n_train_rows':len(f['train_idx']),'n_eval_obs':len(f['eval_original_idx']),'n_hot_views':flight_hot[g],
            'n_hot_track_ids':len(tracks[g]),'largest_two_track_sizes':sorted(tracks[g].values(),reverse=True)[:2]}),flush=True)
    if save:
        out=root/'runs/research_20261202'/('paired_source_folds_'+'_'.join(folds)+'_v1.json'); out.parent.mkdir(exist_ok=True)
        contents=json.dumps(receipt,ensure_ascii=False,separators=(',',':')).encode('utf-8')
        # Excl: 不覆寫既有收據；失敗留下的半份也不可能通過解碼及 digest 核對。
        with out.open('xb') as stream: stream.write(contents)
        require(out.read_bytes()==contents, 'receipt round trip mismatch')
        print(json.dumps({'saved_receipt':out.name,'sha256':sha(contents)}),flush=True)


def selftest():
    groups={'a':'A','b':'B'}
    rows=[{'key':'train/IR/image/a.jpg','frame':'a','group':'A','obj':'0'}, {'key':'train/IR/image/b.jpg','frame':'b','group':'B','obj':'0'},
          {'key':'synth/a/1/neg_blob','frame':'synthetic_a','group':'EXT','obj':'0'}, {'key':'synth/b/1/pos_V1','frame':'synthetic_b','group':'EXT','obj':'0'}]
    refs=[lineage(r,groups) for r in rows]; fa=split_one(refs,rows,'A'); fb=split_one(refs,rows,'B')
    require(fa['train_idx']==[1,3] and fa['eval_original_idx']==[0] and fb['train_idx']==[0,2] and fb['eval_original_idx']==[1], 'fold membership')
    for key in ('synth/other/1/neg_blob','synth/a/b/1/neg_blob','train/IR/image/a.jpg'):
        try: lineage(dict(rows[2],key=key),groups)
        except ValueError: pass
        else: raise AssertionError('accepted an unknown donor')
    try: split_one(refs,rows,'missing')
    except ValueError: pass
    else: raise AssertionError('silently fell back from empty fold')
    print('來源隔離自測通過：原圖、合成背景、等量換成員、空留出、未知鍵。')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); m=p.add_mutually_exclusive_group(required=True); m.add_argument('--self-test',action='store_true'); m.add_argument('--fold',action='append'); p.add_argument('--save',action='store_true')
    args=p.parse_args()
    if args.self_test:
        require(not args.save,'self-test does not write receipts'); selftest()
    else:
        run(Path(sys.executable).parents[2],args.fold,args.save)
