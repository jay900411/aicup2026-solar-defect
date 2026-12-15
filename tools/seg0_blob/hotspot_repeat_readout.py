"""#208：只用訓練集。以相同的名額檢查精修前後的互補，並檢查另一視角是否比單張或錯板多提供資訊。

在資料主機上執行：python -I -B hotspot_repeat_readout.py --root <ROOT>。不訓練、不讀測試、不寫檔。
沿用 11/19 已產出的有向板內熱區，不宣稱這是新的精配準；新測試是把它加在正式分類器的名次上。
"""
from argparse import ArgumentParser
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path


def ranks2(values):
    """兩倍的中間名次（從零起）；以整數保證名次相加仍正確辨識同分。"""
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError('empty or non-finite scores')
    ordered = sorted(values)
    return [bisect_left(ordered, x) + bisect_right(ordered, x) - 1 for x in values]


def plus(a, b, weight_a=1):
    return [weight_a*x + y for x, y in zip(a, b, strict=True)]


def select(scores, hot):
    # 絕對名額只依切片數，不讀答案。邊界同分時以預先排序的物件鍵解同分，另報可能命中範圍。
    k = (len(hot) + 19) // 20
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    cut = scores[order[k-1]]
    pos = {i for i in order[:k] if hot[i]}
    hi = [y for x, y in zip(scores, hot, strict=True) if x > cut]
    tied = [y for x, y in zip(scores, hot, strict=True) if x == cut]
    slots = k-len(hi)
    return pos, {'budget': k, 'tp': len(pos), 'fp': k-len(pos), 'fn': sum(hot)-len(pos),
                 'tp_if_tied': [sum(hi)+max(0, slots-tied.count(False)), sum(hi)+min(slots, sum(tied))]}


def equal_track_auc(scores, hot, tracks):
    # 同一類中每一條估計的板子軌跡合計權重 1。少數逐張標記不一致的板子可出現在兩類，不能當成獨立正負個案。
    counts = Counter(zip(hot, tracks, strict=True))
    ns = sum(not y for y, _ in counts); ps = len(counts)-ns
    if not ns or not ps:
        return None
    by_score = defaultdict(lambda: [0., 0.])
    for x, y, e in zip(scores, hot, tracks, strict=True):
        by_score[x][int(y)] += 1/counts[y, e]
    wins = below = 0.
    for x in sorted(by_score):
        neg, pos = by_score[x]; wins += pos*(below+neg/2); below += neg
    return round(wins/(ns*ps), 5)


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_arm(directory, arm, fold, render, keys):
    allowed = set(keys); score = [0]*len(keys)
    for seed in range(3):
        path = directory/('arm2b_'+arm)/f'arm2b_G{fold}_s{seed}_{render}.json'
        vals = {}
        for frame, entries in load(path).items():
            for row in entries:
                k = frame, int(row['obj'])
                if k in allowed:
                    check(k not in vals, f'duplicate score: {k}')
                    vals[k] = float(row['lp_cls'][1])  # 不退回捨入過的機率。
        check(vals.keys() == allowed, f'incomplete held-out keys: {path.name}')
        score = plus(score, ranks2([vals[k] for k in keys]))
    return score


def trace_count(ids, keys, frame, hot_entity):
    e = [hot_entity.get(f'{frame[keys[i]]}|{keys[i][1]//2}') for i in ids]
    return {'views': len(e), 'track_ids': len(set(e)-{None}), 'no_id': e.count(None)}


def run(root):
    der = root/'data/derived'; runs = root/'runs'; scores_dir = runs/'synth_keep/aicup_synth'
    with (der/'crops_rect/manifest_IR.csv').open(encoding='utf-8-sig', newline='') as f:
        man = list(csv.DictReader(f))
    split = load(der/'split_by_flight.json')
    hot_entity = load(runs/'research_20261125/hot_entities_gtidx.json')
    local = load(runs/'research_20261119/xview_zone.json')['c4']
    xview = {r['v']: r for r in local}; check(len(local)==len(xview), 'duplicate xview key')
    for fold in (2, 3, 4):
        group = f'G{fold:02d}'
        keep = [r for r in man if r['group']==group and int(r['obj'])%2==0 and r['label'] in ('hotspot','solar_panel')]
        rows = {(r['key'],int(r['obj'])): r for r in keep}
        keys = sorted(rows); check(len(keys)==len(keep) and bool(keys), 'duplicate or missing manifest rows')
        frame = {k: r['frame'] for k,r in rows.items()}; hot = [rows[k]['label']=='hotspot' for k in keys]
        # 直接對照官方原始物件順序、類別及分類器實際的折，不以切片或分數檔名當作真值。
        gt_dir = root/'data/train/9_16_train_set/train/IR/label'
        gt = {f: load(gt_dir/(f+'.json'))['shapes'] for f in set(frame.values())}
        for k in keys:
            f=frame[k]; check(int(split[f])==fold, f'wrong fold: {f}')
            check(gt[f][k[1]//2]['label']==rows[k]['label'], f'GT index/label mismatch: {k}')
        whole = None  # 只在 c4 使用配對熱區，s61 沒有同成像熱區表。
        for render in ('s61','c4'):
            a=read_arm(scores_dir,'2f',fold,render,keys); b=read_arm(scores_dir,'2fganall',fold,render,keys)
            mix=plus(a,b); result={}; picked=[]
            for name, values in (('old',a),('refined',b),('mix',mix)):
                p, result[name] = select(values, hot); picked.append(p)
            print(json.dumps({'test':'all','flight':group,'render':render,'rows':len(keys),'hot':sum(hot),'scores':result,
                              'old_only':trace_count(picked[0]-picked[1],keys,frame,hot_entity),
                              'refined_only':trace_count(picked[1]-picked[0],keys,frame,hot_entity)}),flush=True)
            if render=='c4':
                whole=mix
        check(whole is not None, 'missing matching c4 model ranks')
        idx=[]; z=[]; zs=set()
        for i,k in enumerate(keys):
            v=f'{frame[k]}|{k[1]//2}'; row=xview.get(v)
            if row is None:
                continue
            check(row['g']==group and row['hot']==hot[i], f'xview mismatched label/flight: {v}')
            zs.add(v)
            if all(row[t] is not None and math.isfinite(row[t]) for t in ('self','wrong','correct')):
                z.append(row); idx.append(i)
        check(zs=={r['v'] for r in local if r['g']==group}, 'unmatched xview inputs')
        y=[hot[i] for i in idx]; track=[r['e'] for r in z]
        check(len({(frame[keys[i]],e) for i,e in zip(idx,track,strict=True)})==len(idx), 'duplicate frame in track')
        info={'test':'repeat','render':'c4','flight':group,'all_n':len(keys),'all_hot':sum(hot),'matched_n':len(z),'matched_hot':sum(y),
              'hot_tracks':len({e for e,h in zip(track,y) if h}), 'normal_tracks':len({e for e,h in zip(track,y) if not h})}
        if not z or not any(y) or all(y):
            print(json.dumps(info|{'scores':None}),flush=True); continue
        base = ranks2([whole[i] for i in idx]); result={}
        for name in ('model','self','wrong','correct'):
            v=base if name=='model' else plus(base,ranks2([r[name] for r in z]),3)
            _, result[name]=select(v,y); result[name]['track_auc']=equal_track_auc(v,y,track)
        print(json.dumps(info|{'scores':result}),flush=True)


def selftest():
    assert ranks2([2,1,2])==[3,0,3]
    pos, m=select([1,1]+[0]*18,[True,False]+[False]*18)
    assert pos=={0} and m=={'budget':1,'tp':1,'fp':0,'fn':0,'tp_if_tied':[0,1]}
    assert equal_track_auc([3,3,2,1],[True,True,False,True],['x','x','y','z'])==.5
    assert equal_track_auc([2,2],[True,False],[1,2])==.5
    assert equal_track_auc([0],[False],[1]) is None
    print('名次、同分界限、實體等權、無正例：通過')


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__); mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--root',type=Path); mode.add_argument('--root-from-interpreter',action='store_true'); mode.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    if args.self_test:
        selftest()
    else:
        run(args.root if args.root is not None else Path(__import__('sys').executable).parents[2])
