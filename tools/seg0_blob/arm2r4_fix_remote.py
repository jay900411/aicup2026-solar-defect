# 經 stdin 送到 5090：修臂 2r4 的對齊問題後重啟。
# train_cls 要求 --sim-crops 的清單和 --crops 逐列相同（key、obj、idx）。主清單 merged2r4_native 有重複列，所以照它的順序另做 merged2r4_s61
# （列內容取 merged2gsxb_s61 同一個 idx 的那列；陣列硬連結，內容不變），驅動程式的 SIM 改指它，清掉失敗標記與殘檔，再背景啟動。
import csv, json, os, pathlib, shutil, subprocess, sys
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
OUT = A / 'arm2b_2r4'
PS = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -and $_.CommandLine -like '*driver_arm2r4*' } | Select-Object ProcessId | ConvertTo-Json -Compress")
r = subprocess.run(['powershell', '-NoProfile', '-Command', PS], capture_output=True, timeout=90).stdout.decode('utf-8', 'replace').strip()
if r:
    raise SystemExit('driver_arm2r4 還在跑：' + r)


def man(d):
    with open(d / 'manifest_IR.csv', encoding='utf-8') as f:
        rd = csv.DictReader(f); return list(rd), rd.fieldnames


main, _ = man(A / 'merged2r4_native'); s61, f61 = man(A / 'merged2gsxb_s61'); nat, _ = man(A / 'merged2gsx_native')
assert len(s61) == len(nat) and all(a['key'] == b['key'] and a['obj'] == b['obj'] and a['idx'] == b['idx'] for a, b in zip(s61, nat)), '原本兩份就不對齊'
by_idx = {r['idx']: r for r in s61}
new = [by_idx[r['idx']] for r in main]
assert all(a['key'] == b['key'] and a['obj'] == b['obj'] and a['idx'] == b['idx'] for a, b in zip(new, main))
D61 = A / 'merged2r4_s61'
if D61.exists():
    raise SystemExit('merged2r4_s61 exists')
D61.mkdir()
with open(D61 / 'manifest_IR.csv', 'w', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=f61); w.writeheader(); w.writerows(new)
try:
    os.link(A / 'merged2gsxb_s61' / 'crops_IR.npy', D61 / 'crops_IR.npy'); how = 'hardlink'
except OSError as e:
    shutil.copy2(A / 'merged2gsxb_s61' / 'crops_IR.npy', D61 / 'crops_IR.npy'); how = 'copy ' + repr(e)[:60]
drv = REL / 'driver_arm2r4.py'
s = drv.read_text(encoding='utf-8')
old = "CROPS, SIM = A / 'merged2r4_native', A / 'merged2gsxb_s61'"
assert s.count(old) == 1
drv.write_text(s.replace(old, "CROPS, SIM = A / 'merged2r4_native', A / 'merged2r4_s61'  # 11/29 02:4x：sim 清單要和主清單逐列相同"), encoding='utf-8')
removed = []
for p in (OUT / 'FAILED_ARM2B', OUT / 'all_s0.train.log'):
    if p.exists():
        p.unlink(); removed.append(p.name)
if (OUT / 'w_all_s0').exists():
    shutil.rmtree(OUT / 'w_all_s0'); removed.append('w_all_s0')
print(json.dumps({'rows': len(new), 'array': how, 'removed': removed}))
r = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(REL / 'wmi_start.ps1'), '-Script', str(REL / 'job_arm2r4.ps1'), '-Log', str(A / 'arm2r4.log')], capture_output=True)
print('start rc', r.returncode, r.stdout.decode('utf-8', 'replace').strip()[-200:], r.stderr.decode('utf-8', 'replace').strip()[-300:])
