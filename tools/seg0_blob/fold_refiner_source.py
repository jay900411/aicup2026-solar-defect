"""#208：隔離產圖器唯一的來源張量及抽樣入口。只在實際開啟影像時載入影像套件。"""
import csv
import hashlib
import io
import json
from pathlib import Path

from paired_source_split import lineage, require, sha, split_one


RECEIPT_SHA = '68616523562fdabf6344c52cf7850d2bd4d0781232ef8bfb0bf27abdadfd052c'
GROUP_SHA = 'a0a32c7e892a72e42d986e803d8b57afc963c5ceaa959092cb375215ca48c2f8'
MAN_SHA = 'acb616c64340c72f6e7e965368cc99ed129dd24ffc02ad25e6428b99b9000cf6'
NPY_SHA = 'f828b814dc59c21d822e2af437592d5f5e61c15ff22962a2ba5035582b3fd334'
# 獨立見證：不讀 split 收據，從實際 NPY 依原始航次解析背景，按原列順序對第 0 通道取 SHA256。
PIXELS = {
    'G01': 'ad265258f5457fc351c740736a3e7dc11bc1652d69d75a6b8aeed7c162123112',
    'G02': '2083aaeb3e5b78c6725db5659a9d9458b4ce175e05dc5c8f91f6dfc7acccec47',
    'G03': 'e6ce158436172d9d102ab198988e73d00834a71cffd87bc548867ee96f0e1ae5',
    'G04': '79d7b82ec603e87060e1b5c0f8f83dab75476c7d02a2803a5e4179dca86be8ca',
}


def rows_from(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'),newline='')))


def validate_members(rows, groups, fold, report):
    require(fold in PIXELS and report.get('fold')==fold, 'wrong or missing fold')
    require(all(int(r['idx'])==i for i,r in enumerate(rows)), 'manifest row order mismatch')
    expected=split_one([lineage(r,groups) for r in rows],rows,fold)
    for field in ('train_idx','eval_original_idx'):
        v=report.get(field)
        require(type(v) is list and bool(v) and all(type(i) is int for i in v), field+' empty or invalid')
        require(v==expected[field],field+' membership mismatch')
        require(report.get(field+'_sha256')==sha(json.dumps(v,separators=(',',':')).encode('ascii')),field+' digest mismatch')
    for field in ('kept_rows','dropped_rows','train_frames','held_frames'):
        require(expected[field]==report.get(field),field+' mismatch')
    return expected['train_idx']


def bind_source(root, fold, receipt_path, device):
    import numpy as np
    import torch
    folder=root/'runs/synth_keep/aicup_synth/merged2f_s61'
    m=(folder/'manifest_IR.csv').read_bytes(); gp=(root/'data/supplement/SolarDefectDataset_supplement/train_groups.csv').read_bytes()
    raw=Path(receipt_path).read_bytes(); doc=json.loads(raw)
    require(doc.get('format')=='thermal-source-folds/1' and fold in doc.get('folds',{}),'unknown receipt format or fold')
    require(sha(m)==MAN_SHA==doc['manifests_sha256'].get('merged2f_s61'),'source manifest mismatch')
    require(sha(gp)==GROUP_SHA==doc['groups_sha256'],'group manifest mismatch')
    rows=rows_from(m); gr=rows_from(gp); groups={r['frame_id']:r['group'] for r in gr}
    require(len(groups)==len(gr),'duplicate flight frame')
    ids=validate_members(rows,groups,fold,doc['folds'][fold])
    # 驗成員在驗整份收據之前；同數錯成員測例能指認真正擋下它的原因。
    require(sha(raw)==RECEIPT_SHA,'unregistered receipt bytes')
    npy=folder/'crops_IR.npy'
    with npy.open('rb') as f:
        require(hashlib.file_digest(f,'sha256').hexdigest()==NPY_SHA,'source NPY changed')
    full=np.load(npy,mmap_mode='r',allow_pickle=False)
    require(full.shape==(len(rows),2,128,80) and full.dtype==np.uint8,'wrong source dimensions or dtype')
    ids=np.asarray(ids,dtype=np.int64); S=torch.empty((len(ids),128,80),dtype=torch.uint8,device=device)
    # 張量只分配合格成員；後面的訓練、來源圖評估和輸出樣本都不再有全池索引可用。
    for k in range(0,len(ids),256):
        part=np.ascontiguousarray(full[ids[k:k+256],0]); S[k:k+len(part)].copy_(torch.from_numpy(part))
    actual=hashlib.sha256()
    for chunk in S.split(256):
        actual.update(chunk.detach().cpu().contiguous().numpy().tobytes())
    require(actual.hexdigest()==PIXELS[fold],'bound source tensor differs from independent pixel witness')
    selected=[rows[i] for i in ids]; syn=np.array([r['group']=='EXT' for r in selected]); hot=np.array([r['label']=='hotspot' for r in selected])
    info={'held_flight':fold,'receipt_sha256':RECEIPT_SHA,'train_idx_sha256':doc['folds'][fold]['train_idx_sha256'],
          'eval_original_idx_sha256':doc['folds'][fold]['eval_original_idx_sha256'],'source_npy_sha256':NPY_SHA,
          'source_tensor_sha256':actual.hexdigest(),'rows':len(ids),'real_rows':int((~syn).sum()),'synthetic_rows':int(syn.sum()),
          'eval_original_rows':len(doc['folds'][fold]['eval_original_idx'])}
    return S, syn, hot, ids, npy, info


def draw_source(S, batch_size):
    import torch
    require(batch_size>0,'source batch must be nonempty')
    bi=torch.randint(0,len(S),(batch_size,),device=S.device)
    return bi, S[bi]


def check_draw(bi, images, ids, npy):
    import numpy as np
    # 只做乾跑與訓練的第一批，不在逐步訓練中重讀整檔。
    original=ids[bi.detach().cpu().numpy()]; expected=np.load(npy,mmap_mode='r',allow_pickle=False)[original,0]
    require(np.array_equal(expected,images.detach().cpu().numpy()),'real sampled pixels do not match original rows')
    return {'n':len(original),'drawn_original_indices_sha256':sha(json.dumps(original.tolist(),separators=(',',':')).encode('ascii'))}
