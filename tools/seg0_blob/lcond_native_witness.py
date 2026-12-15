"""CPU：獨立從官方 IR 原照片及標註重做每個原始實拍切片；不訓練、不寫資料。
只核原框（偶數 obj），不把其擾動複本算第二個實拍物件。另核本批三份原庫 NPY 鎖定值。
"""
import csv,hashlib,json,sys
from collections import Counter
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(sys.executable).parents[2];sys.path.insert(0,str(ROOT/'code_releases/hardneg-fb291de/src'))
from spkit.data.crops import ordered_quad,warp_module


def run():
    a=ROOT/'runs/synth_keep/aicup_synth';folder=a/'merged2f_native'; tr=ROOT/'data/train/9_16_train_set/train/IR'; arr=np.load(folder/'crops_IR.npy',mmap_mode='r',allow_pickle=False); counts=Counter();hh=hashlib.sha256(); prev=None
    with (folder/'manifest_IR.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if r['group']=='EXT' or int(r['obj'])%2:continue
            fr=r['frame'];j=int(r['obj'])//2
            if fr!=prev:
                prev=fr;color=cv2.imread(str(tr/'image'/(fr+'.jpg')),cv2.IMREAD_COLOR)
                if color is None:raise ValueError('missing original photo')
                img=cv2.cvtColor(color,cv2.COLOR_BGR2GRAY); labels=json.loads((tr/'label'/(fr+'.json')).read_bytes())['shapes']
            o=labels[j];
            if o['label']!=r['label']:raise ValueError('original label mismatch')
            q=cv2.boxPoints(cv2.minAreaRect(np.asarray(o['points'],np.float32))).astype(np.float32);c=q.mean(0);q=(q-c)@np.eye(2,dtype=np.float32).T*1.+c+np.zeros(2,np.float32); tile=warp_module(img,ordered_quad(q),80,128)
            if not np.array_equal(tile,arr[int(r['idx']),0]):raise ValueError(f'original input mismatch: {fr}|{j}')
            hh.update(tile.tobytes()); counts[o['label']]+=1
    if counts!={'solar_panel':26257,'hotspot':444} or hh.hexdigest()!='bbfe21038a4984a3d55039e7217a1a1ac91042c49e5b70e070e7893397b7d585':raise ValueError('original source witness mismatch')
    expected={'merged2f_native':'f12a594eb331a862af3f8c4b92da03ce4702ef577ce50fe4be8b7de8245bfeb9','merged2bii_s61':'c5f25db7727f3aac938fdd0478a52c95ca27e482937a65d21753423037a75a85','merged2bii_native':'c0ff966fd4bd88e718f9b46547a9bb475c8fc205982282aab5387e06201ec6a4'}
    for name,h in expected.items():
        with (a/name/'crops_IR.npy').open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=h:raise ValueError('source library changed: '+name)
    print(json.dumps({'classes':dict(counts),'recut_channel0_sha256':hh.hexdigest(),'library_pins':expected}))
if __name__=='__main__':run()
