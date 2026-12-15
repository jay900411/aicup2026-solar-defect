"""CPU，從段 0 原始影像與未捨入的偵測四角重切所有會用到的第 0 通道；不讀測試答案，不改資料。
只新建/核對小型來源收據。跨組換兩列是記憶體中的反例，不動原檔。
"""
from collections import defaultdict
import csv, hashlib, json, pathlib, sys
import cv2
import numpy as np
R=pathlib.Path(sys.executable).parents[2]; sys.path.insert(0,str(R/'code_releases/hardneg-fb291de/src'))
from spkit.data.crops import ordered_quad,warp_module
from spkit.data.ironbow import IronbowLUT


def sha(b):return hashlib.sha256(b).hexdigest()
def run():
    v=R/'runs/submit/v5c'; d=v/'crops_ir'; sp=R/'code_releases/fold208-7c0986985dac/seg0_frames.json'
    assert sha(sp.read_bytes())=='9354b598aed6a165f4c14e5951040101d497a1797c70c62aa2d955e1e39d4b6f'; frames=set(json.loads(sp.read_bytes())); held=set(np.random.default_rng(12345).choice(sorted(frames),len(frames)//5,replace=False).tolist())
    with (d/'manifest_IR.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    ar=np.load(d/'crops_IR.npy',mmap_mode='r',allow_pickle=False); det=json.loads((v/'det_ir.json').read_bytes())['pred']; by=defaultdict(list); per={}; assert all(int(r['idx'])==i for i,r in enumerate(rows))
    for r in rows:
        if pathlib.Path(r['key']).stem in frames:by[r['key']].append(r)
    assert {pathlib.Path(k).stem for k in by}==frames
    lut=IronbowLUT.load(str(R/'data/derived/ironbow_lut.json'),fast=True); checked=0
    for key,records in sorted(by.items()):
        assert {int(r['obj']) for r in records}==set(range(len(det[key])))
        image=cv2.imread(str(R/'data/test/9_30_test_set'/key),cv2.IMREAD_COLOR); assert image is not None; gray=lut.to_gray(image)
        for r in records:
            q=ordered_quad(det[key][int(r['obj'])]['points']); actual=warp_module(gray,q,80,128); idx=int(r['idx']); group='hold' if pathlib.Path(key).stem in held else 'train'
            assert np.array_equal(actual,ar[idx,0]),f'recut mismatch: {key} object {r["obj"]}'; per[idx]=(group,actual.tobytes()); checked+=1
    keys=sorted(per); a=next(i for i in keys if per[i][0]=='train'); b=next(i for i in keys if per[i][0]=='hold' and per[i][1]!=per[a][1]); got={}; counts={}
    for group in ('train','hold'):
        h=hashlib.sha256(); swapped=hashlib.sha256(); n=0
        for k in keys:
            if per[k][0]!=group:continue
            h.update(per[k][1]); swapped.update(per[b if k==a else a if k==b else k][1]); n+=1
        assert swapped.digest()!=h.digest(); got[group]=h.hexdigest(); counts[group]=n
    assert counts=={'train':11730,'hold':2835}; report={'checked':checked,'manifest_sha256':sha((d/'manifest_IR.csv').read_bytes()),'pixels_sha256':got,'counts':counts,'cross_group_swap_rejected':True}
    p=R/'runs/research_20261202/local_target_pixels_v1.json'; raw=json.dumps(report,sort_keys=True,separators=(',',':')).encode();
    if p.exists():assert p.read_bytes()==raw
    else:
        with p.open('xb') as f:f.write(raw)
    assert p.read_bytes()==raw; print(json.dumps(report|{'receipt_sha256':sha(raw)}))
if __name__=='__main__':run()
