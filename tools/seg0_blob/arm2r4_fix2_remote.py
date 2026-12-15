# 經 stdin 送到 5090：臂 2r4 第二個修正。train_cls 的 --sim-crops 特徵表用「列數」開陣列、用 idx 填，假設清單一列對應陣列一列。
# 做法：照 merged2r4_native 清單的順序，從原陣列取列（含重複）寫成新的 crops_IR.npy，清單 idx 改成 0..N−1；s61 那份同樣處理。
# 安全：新資料夾裡的陣列現在是原檔的硬連結——先刪連結（原檔不動）再寫新檔；動手前後各算一次兩個原檔的 SHA-256，必須相同。
import csv, hashlib, json, os, pathlib, shutil, subprocess, sys
import numpy as np
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'; OUT = A / 'arm2b_2r4'
PS = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -and $_.CommandLine -like '*driver_arm2r4*' } | Select-Object ProcessId | ConvertTo-Json -Compress")
r = subprocess.run(['powershell', '-NoProfile', '-Command', PS], capture_output=True, timeout=90).stdout.decode('utf-8', 'replace').strip()
if r:
    raise SystemExit('driver_arm2r4 還在跑：' + r)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


ORIG = {'native': A / 'merged2gsx_native' / 'crops_IR.npy', 's61': A / 'merged2gsxb_s61' / 'crops_IR.npy'}
h0 = {k: sha(p) for k, p in ORIG.items()}
info = {'orig_sha_before': {k: v[:16] for k, v in h0.items()}}
for name, src_key in (('merged2r4_native', 'native'), ('merged2r4_s61', 's61')):
    d = A / name
    with open(d / 'manifest_IR.csv', encoding='utf-8') as f:
        rd = csv.DictReader(f); rows = list(rd); fields = rd.fieldnames
    old_idx = np.array([int(r['idx']) for r in rows])
    src = np.load(ORIG[src_key], mmap_mode='r')
    new = np.ascontiguousarray(src[old_idx])
    tgt = d / 'crops_IR.npy'
    if tgt.exists():
        os.remove(tgt)
    np.save(tgt, new)
    for i, r in enumerate(rows):
        r['idx'] = str(i)
    with open(d / 'manifest_IR.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    chk = np.load(tgt, mmap_mode='r')
    info[name] = {'rows': len(rows), 'array_shape': list(chk.shape), 'spot_check_equal': bool(np.array_equal(chk[123], src[old_idx[123]]) and np.array_equal(chk[-1], src[old_idx[-1]]))}
h1 = {k: sha(p) for k, p in ORIG.items()}
info['orig_unchanged'] = h0 == h1
assert h0 == h1, '原檔被改動了'
a = list(csv.DictReader(open(A / 'merged2r4_native' / 'manifest_IR.csv', encoding='utf-8'))); b = list(csv.DictReader(open(A / 'merged2r4_s61' / 'manifest_IR.csv', encoding='utf-8')))
info['aligned'] = len(a) == len(b) and all(x['key'] == y['key'] and x['obj'] == y['obj'] and x['idx'] == y['idx'] for x, y in zip(a, b))
assert info['aligned']
removed = []
for p in (OUT / 'FAILED_ARM2B', OUT / 'all_s0.train.log'):
    if p.exists():
        p.unlink(); removed.append(p.name)
if (OUT / 'w_all_s0').exists():
    shutil.rmtree(OUT / 'w_all_s0'); removed.append('w_all_s0')
info['removed'] = removed
print(json.dumps(info, ensure_ascii=False))
r = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(REL / 'wmi_start.ps1'), '-Script', str(REL / 'job_arm2r4.ps1'), '-Log', str(A / 'arm2r4.log')], capture_output=True)
print('start rc', r.returncode, r.stdout.decode('utf-8', 'replace').strip()[-200:], r.stderr.decode('utf-8', 'replace').strip()[-300:])
