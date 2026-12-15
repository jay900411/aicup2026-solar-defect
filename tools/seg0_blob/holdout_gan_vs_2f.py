# 本機（12/01）：產生遠端程式 holdout_gan_vs_2f_remote.py——臂 2f 與 2fganall 的留出讀數（同 arm2_readout_template 的 R1／R2），
#   含 g1 精修過的「留出真實切片」s61gan（有官方標籤）。用途（12/01）：同一個折的模型打 s61 對 s61gan，
#   精修後真熱點還找得到 → g1 保住熱點內容；找不到 → 產生方式要改。只回答這件事，不拿來預測段 0 挑法。
# 用法：AICUP_WORK=... python holdout_gan_vs_2f.py（產生遠端程式）；跑完用 --summarize <json> 整理。
import json
import os
import pathlib
import statistics
import sys
from collections import defaultdict

if len(sys.argv) > 2 and sys.argv[1] == '--summarize':
    d = json.loads(pathlib.Path(sys.argv[2]).read_text())
    agg = defaultdict(list)
    for k, v in d.items():
        arm, fl, s, c = k.split('|')
        agg[(fl, arm, c)].append((s, v['R1'], v['R2'], v['n']))
    for fl in ('G03', 'G02', 'G04'):
        for c in ('s61', 'c4', 's61gan'):
            for arm in ('arm2b_2f', 'arm2b_2fganall'):
                L = sorted(agg.get((fl, arm, c), []))
                if not L:
                    continue
                r1 = [x[1] for x in L if x[1] is not None]; r2 = [x[2] for x in L if x[2] is not None]
                print(f'{fl} {c:7s} {arm:15s} R1 {[round(x, 3) for x in r1]} 平均 {statistics.fmean(r1):.3f} ｜ R2 {[round(x, 3) for x in r2]} 平均 {statistics.fmean(r2):.3f} ｜ n(熱,亮正常,正常)={L[0][3]}')
    sys.exit(0)
J = pathlib.Path(os.environ['AICUP_WORK']) / 'v20' / 'hn_r1'
t = (J / 'arm2_readout_template.py').read_text(encoding='utf-8')
head = t[:t.index('out = {}')].replace("A2 = pathlib.Path(r'__ARM2_DIR__')\n", '')
tail = '''
out = {}
AS = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
for arm in ('arm2b_2f', 'arm2b_2fganall'):
    for f, fl in FL.items():
        for c in ('s61', 'c4', 's61gan'):
            for p in sorted((AS / arm).glob(f'arm2b_G{f}_s*_{c}.json')):
                out[f'{arm}|{fl}|{p.stem.split("_")[-2]}|{c}'] = readout(p, fl)
print(json.dumps(out))
'''
(J / 'holdout_gan_vs_2f_remote.py').write_text('# 經 stdin 送到 5090（只讀）：臂 2f 與 2fganall 的留出讀數，含 g1 精修過的留出真實切片 s61gan。\n' + head + tail, encoding='utf-8')
print(J / 'holdout_gan_vs_2f_remote.py')
