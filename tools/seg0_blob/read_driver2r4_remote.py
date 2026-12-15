# 經 stdin 送到 5090（只讀）：印出 driver_arm2r4.py 與 job_arm2r4.ps1 全文（帳號名遮掉），和 arm2r4.log 各次訓練的起訖時間。
import pathlib, re, sys
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
acct = ROOT.parent.name
for n in ('driver_arm2r4.py', 'job_arm2r4.ps1'):
    print('=====', n)
    print((REL / n).read_text(encoding='utf-8', errors='replace').replace(acct, '<acct>'))
print('===== arm2r4.log (start/done lines)')
p = A / 'arm2r4.log'
if p.exists():
    for l in p.read_text(encoding='utf-8', errors='replace').splitlines():
        if re.search(r'start|done|DONE|FAIL|train=|elapsed|sec', l):
            print(l[:220].replace(acct, '<acct>'))
for d in sorted((A / 'arm2b_2r4').glob('*.train.log'))[:2]:
    t = d.read_text(encoding='utf-8', errors='replace').splitlines()
    print('=====', d.name, len(t), 'lines')
    for l in t[:6] + t[-4:]:
        print(l[:220].replace(acct, '<acct>'))
