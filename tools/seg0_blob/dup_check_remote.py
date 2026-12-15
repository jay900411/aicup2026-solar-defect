# 經 stdin 送到 5090（只讀，不刪）：刪除前的核對。
# 1) runs/submit 各版的大檔（crops_*.npy 等）：位元組大小；和別的檔同大小的才算完整 SHA-256，依雜湊分組 → 逐位元相同的重複檔。
# 2) 兩個中止的偵測器訓練和完成的重跑：args.yaml 的資料、輪數、批次、影像尺寸，results.csv 跑了幾輪。
# 3) selftrain_seg0_llp_smoke：檔案清單。
import collections, hashlib, json, os, sys, pathlib
ROOT = pathlib.Path(sys.executable).parents[2]
SUB = ROOT / 'runs/submit'
files = []
for d in sorted(SUB.iterdir()):
    if d.is_dir():
        for p in d.rglob('*'):
            if p.is_file() and p.stat().st_size >= 50e6:
                files.append(p)
by_size = collections.defaultdict(list)
for p in files:
    by_size[p.stat().st_size].append(p)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


rows = []
for s, ps in by_size.items():
    for p in ps:
        rows.append([str(p.relative_to(ROOT)).replace('\\', '/'), s, sha(p) if len(ps) > 1 else None])
groups = collections.defaultdict(list)
for r in rows:
    if r[2]:
        groups[r[2]].append(r[0])
out = {'submit_big_files': sorted(rows), 'identical_groups': [sorted(v) for v in groups.values() if len(v) > 1]}


def run_info(rel):
    d = ROOT / rel; info = {'exists': d.exists()}
    a = d / 'args.yaml'
    if a.exists():
        kv = {}
        for line in a.read_text(encoding='utf-8', errors='replace').splitlines():
            if ':' in line:
                k, v = line.split(':', 1)
                if k.strip() in ('data', 'epochs', 'batch', 'imgsz', 'model', 'name', 'project'):
                    kv[k.strip()] = v.strip()[-80:]
        info['args'] = kv
    r = d / 'results.csv'
    if r.exists():
        info['results_rows'] = max(0, len(r.read_text(encoding='utf-8', errors='replace').strip().splitlines()) - 1)
    info['files'] = sorted([str(p.relative_to(d)).replace('\\', '/'), round(p.stat().st_size / 1e6)] for p in d.rglob('*') if p.is_file())[:12] if d.exists() else []
    return info


out['runs'] = {rel: run_info(rel) for rel in ('runs/det/ir_foldD.killed_b4', 'runs/det/ir_foldD_b2', 'runs/det/joint_mc3_aborted_20261107', 'runs/det/joint_mc3',
                                                 'runs/selftrain_seg0_llp_smoke', 'runs/selftrain_seg0_llp_full_s0')}
print(json.dumps(out, ensure_ascii=False))
