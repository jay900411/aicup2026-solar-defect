"""把已封存的 g1 源碼組成獨立、可閱讀的折內訓練入口；不修改既有部署或舊網路定義。

python -I -B tools/seg0_blob/build_fold_refiner.py --out <全新資料夾>
使用的確切基底等同當初實際部署檔（整檔 SHA）。基底變了必須重新審閱，不能模糊替換。
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

BASE_SHA='7c0bd2a46bdefb4b441831008aab1a052627e64a268bfffd6724923dd3154fd7'
HERE=Path(__file__).resolve().parent

SETUP='''ap.add_argument('--fold',required=True,choices=('G01','G02','G03','G04'))
ap.add_argument('--receipt',required=True,help='來源隔離收據，不接受未登記或空清單')
mode=ap.add_mutually_exclusive_group(required=True)
mode.add_argument('--audit-source',action='store_true'); mode.add_argument('--train',action='store_true')
a=ap.parse_args()
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from fold_refiner_source import bind_source, check_draw, draw_source
if (a.cfg,a.ngf,a.nb,a.lam_nce,a.lam_low,a.lr,a.seed,a.iters)!=('g1',64,9,1.,5.,.0002,0,30000) or a.bs<1 or a.smoke<0 or (a.train and not a.smoke and a.bs!=32):
    raise ValueError('not the registered g1 recipe')
ROOT=pathlib.Path(sys.executable).parents[2]; A=ROOT/'runs/synth_keep/aicup_synth'
OUT=A/'gan2f_source_folds'/a.fold/(f'smoke_{a.smoke}_b{a.bs}' if a.smoke else 'g1')
if a.train and OUT.exists(): raise FileExistsError('isolated run already exists')
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev='cpu' if a.audit_source else 'cuda'
S,is_syn,is_hot,source_ids,source_file,intake=bind_source(ROOT,a.fold,a.receipt,dev)
if a.audit_source:
    draws=[]
    for _ in range(3):
        bi,xs_u8=draw_source(S,a.bs); draws.append(check_draw(bi,xs_u8,source_ids,source_file))
    print(json.dumps(dict(intake,mode='audit-source',draws=draws)),flush=True)
    raise SystemExit(0)
# 此入口只從頭訓練；完整工作與 smoke 都只能在全新工作目錄啟動。
segraw=(pathlib.Path(__file__).parent/'seg0_frames.json').read_bytes()
import hashlib
if hashlib.sha256(segraw).hexdigest()!=__TARGET_HASH__: raise ValueError('unexpected target frame list')
SEG0=set(json.loads(segraw))
OUT.mkdir(parents=True,exist_ok=False)
(OUT/'source_intake.json').write_text(json.dumps(intake,indent=2),encoding='utf-8')
LOG=open(OUT/'train.log','x',encoding='utf-8')
def log(*s):
    print(time.strftime('%H:%M:%S')+' '+' '.join(str(x) for x in s),file=LOG,flush=True)
'''


def replace_once(text, old, new):
    if text.count(old)!=1: raise ValueError('baseline seam is missing or ambiguous')
    return text.replace(old,new,1)


def target_bytes():
    segments=json.loads((HERE.parents[1]/'docs/ops/test_segments.json').read_text(encoding='utf-8'))
    rows=sorted(Path(f).stem for s in segments if s['seg']==0 for f in s['frames'])
    if len(set(rows))!=len(rows) or not rows: raise ValueError('bad segment frame list')
    return json.dumps(rows).encode('utf-8')


def build_entry(base):
    if hashlib.sha256(base).hexdigest()!=BASE_SHA: raise ValueError('unrecognised g1 source version')
    program=base.decode('utf-8'); left=program.index('a = ap.parse_args()'); right=program.index("te = ROOT / 'runs' / 'submit'")
    setup=SETUP.replace('__TARGET_HASH__',repr(hashlib.sha256(target_bytes()).hexdigest()))
    program=program[:left]+setup+program[right:]
    program=replace_once(program,'    bi = torch.randint(0, S.shape[0], (a.bs,), device=dev); ri = torch.randint(0, RT.shape[0], (a.bs,), device=dev)\n    xs_u8 = S[bi]; xr_u8 = RT[ri]',
        "    bi, xs_u8 = draw_source(S, a.bs)\n    ri = torch.randint(0, RT.shape[0], (a.bs,), device=dev); xr_u8=RT[ri]\n    if it==1:\n        (OUT/'first_source_batch.json').write_text(json.dumps(check_draw(bi,xs_u8,source_ids,source_file)),encoding='utf-8')")
    # 只縮小評估時分批推論，避免把 512／256 張一起送卡；不更動訓練步數、架構、權重或損失。
    for old,new in [('after = refine(G_ema, before)','after = refine(G_ema, before, bs=64)'),
                    ('range(0, len(u8), 256)','range(0, len(u8), 64)'),('u8[i:i + 256].float()','u8[i:i + 64].float()'),
                    ('X[i:i + 512])).squeeze(1) for i in range(ntr, len(X), 512)','X[i:i + 64])).squeeze(1) for i in range(ntr, len(X), 64)')]:
        program=replace_once(program,old,new)
    ast.parse(program)
    return '# 來源按航次隔離；用 --audit-source 或 --train、--fold、--receipt。基底 SHA256：'+BASE_SHA+'\n'+program


def build(out):
    files={'gan_refine_fold.py':build_entry((HERE/'gan_refine_2f.py').read_bytes()).encode('utf-8'),
           'seg0_frames.json':target_bytes()}
    for name in ('fold_refiner_source.py','paired_source_split.py'):
        files[name]=(HERE/name).read_bytes()
    hashes={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
    out.mkdir(parents=True,exist_ok=False)
    for name,data in files.items():
        with (out/name).open('xb') as f: f.write(data)
    (out/'bundle.json').write_text(json.dumps(hashes,sort_keys=True),encoding='utf-8')
    return hashes


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--out',required=True,type=Path)
    print(json.dumps(build(ap.parse_args().out)))
