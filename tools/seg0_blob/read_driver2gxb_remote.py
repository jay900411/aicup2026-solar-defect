# 經 stdin 送到 5090（只讀）：印 driver_arm2gxb.py 的參數行（CROPS／SIM／訓練參數），和 2gsxb 留出種子 0 的訓練紀錄開頭與 train= 行。
import pathlib, re, sys
ROOT = pathlib.Path(sys.executable).parents[2]
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
acct = ROOT.parent.name
for n in ('driver_arm2gxb.py',):
    p = REL / n
    print('=====', n, p.exists())
    if p.exists():
        for l in p.read_text(encoding='utf-8', errors='replace').splitlines():
            if re.search(r'CROPS|SIM|--epochs|--p-sim|VAR|assert|OUT =|S61B', l):
                print(l[:230].replace(acct, '<acct>'))
d = A / 'arm2b_2gsxb'
print('===== arm2b_2gsxb files', sorted(x.name for x in d.glob('*.json'))[:30])
for t in ('G4_s0', 'G2_s0', 'all_s0'):
    p = d / f'{t}.train.log'
    if p.exists():
        L = p.read_text(encoding='utf-8', errors='replace').splitlines()
        print('=====', t, [l[:160] for l in L[:3]], L[-1][:120])
