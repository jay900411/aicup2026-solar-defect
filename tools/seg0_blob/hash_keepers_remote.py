# 經 stdin 送到 5090（只讀）：最終提交鏈上「要留」的模型檔，逐檔 SHA-256（給 docs/ops/artifacts.md、刪除前備查）。
import hashlib, json, os, sys, tempfile, pathlib, time
ROOT = pathlib.Path(sys.executable).parents[2]
A = pathlib.Path(tempfile.gettempdir()) / 'aicup_synth'
D = ['runs/det/eo_foldD_b2', 'runs/det/eo_foldE_b2', 'runs/det/ir_foldD_b2', 'runs/det/ir_foldE_b2', 'runs/det/joint_mc3', 'runs/det/eo_crack1600',
     'runs/cls/ir_tg_t_foldall', 'runs/selftrain_seg0_r2', 'runs/selftrain_seg0_r3', 'runs/selftrain_seg0_r4',
     'runs/selftrain_seg0_r9t_full', 'runs/selftrain_seg0_r9t_full_s1', 'runs/selftrain_seg0_r9t_full_s2']


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


out = []
for rel in D:
    base = ROOT / rel
    for p in sorted(base.rglob('*.pt')) if base.exists() else []:
        out.append(['D:/' + str(p.relative_to(ROOT)).replace('\\', '/'), p.stat().st_size, time.strftime('%m-%d', time.localtime(p.stat().st_mtime)), sha(p)])
for name in ('arm2b_2f', 'arm2b_2gsxb'):
    for p in sorted((A / name).rglob('*.pt')):
        out.append(['C:temp/aicup_synth/' + str(p.relative_to(A)).replace('\\', '/'), p.stat().st_size, time.strftime('%m-%d', time.localtime(p.stat().st_mtime)), sha(p)])
hf = ROOT / 'cache/hf/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots'
print(json.dumps({'files': out, 'qwen3vl8b_revision': [x.name for x in hf.iterdir()] if hf.exists() else []}, ensure_ascii=False))
