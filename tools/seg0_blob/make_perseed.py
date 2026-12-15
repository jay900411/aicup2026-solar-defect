# 本機：從 ens_baseline_s61b_remote.py 取前半（資料載入與指標定義，原封不動），接上逐種子讀數，寫成 holdout_perseed_remote.py。
# 讀數：臂 2gsxb 與 2r4（D: runs/synth_keep/aicup_synth），G03／G02／G04 × 種子 0–2，各自與三種子集成的 R1、R2、實體 R1、否決 AUC（s61b 切片）。
import os, pathlib
W = pathlib.Path(__file__).resolve().parents[2]
J = pathlib.Path(os.environ['AICUP_WORK']) / 'v20/hn_r1'
src = (W / 'tools/seg0_blob/ens_baseline_s61b_remote.py').read_text(encoding='utf-8')
head = src[:src.index('ARMS = {')]
head = head.replace('# 經 stdin 送到 5090（只讀', '# 經 stdin 送到 5090（只讀；11/29 逐種子版，給量的對照 2gsxb 對 2r4', 1)
tail = r'''
SK = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
ARMS = {'2gsxb': lambda f, s: SK / 'arm2b_2gsxb' / f'arm2b_G{f}_s{s}_s61b.json', '2r4': lambda f, s: SK / 'arm2b_2r4' / f'arm2b_G{f}_s{s}_s61b.json'}
out = collections.defaultdict(dict)
for f in ('3', '2', '4'):
    fl = 'G0' + f
    base = load_c(sorted((ROOT / 'runs/research_20261119/lp').glob(f'ir_rect_noctx_lofo1_G{f}_s*_s61.json'))[0])
    rows = [ko for ko in base if man.get(ko, (None,))[0] == fl and man[ko][1] in ('hotspot', 'solar_panel')]
    y = np.array([man[ko][1] == 'hotspot' for ko in rows])
    isspot = np.array([(not yy) and ((ko[0], ko[1] // 2) in spot) for ko, yy in zip(rows, y)])
    a0 = ens(sorted((ROOT / 'runs/research_20261119/lp').glob(f'ir_rect_noctx_lofo1_G{f}_s*_s61.json')), rows)
    top = np.argsort(-a0, kind='mergesort')[:int(2 * y.sum())]

    def metrics(m):
        he, se = collections.defaultdict(list), collections.defaultdict(list)
        for i, (ko, yy) in enumerate(zip(rows, y)):
            fr = man[ko][2]
            if yy:
                he[ent_hot.get(f'{fr}|{ko[1] // 2}', 'u')].append(m[i])
            elif isspot[i]:
                r0 = find((fr, ko[1] // 2)); se[r0].append(m[i])
        return {'R1': auc(m[y], m[isspot]), 'R2': auc(m[y], m[~y]), 'R1_entity': auc([np.mean(v) for v in he.values()], [np.mean(v) for v in se.values()]),
                'veto': auc(m[top][y[top]], m[top][~y[top]])}
    for arm, fn in ARMS.items():
        paths = [fn(f, s) for s in '012']
        if not all(p.exists() for p in paths):
            out[arm][fl] = 'missing ' + ','.join(str(p.name) for p in paths if not p.exists()); continue
        res = {f's{s}': metrics(ens([p], rows)) for s, p in zip('012', paths)}
        res['ens'] = metrics(ens(paths, rows))
        out[arm][fl] = res
print(json.dumps(out))
'''
(J / 'holdout_perseed_remote.py').write_text(head + tail, encoding='utf-8')
import ast
ast.parse(head + tail); print('ok', len(head + tail))
