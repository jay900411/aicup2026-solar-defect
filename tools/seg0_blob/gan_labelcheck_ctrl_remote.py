# 經 stdin 送到 5090：g1 標記保留檢查「翻轉很多」的兩種解釋要分開——
#   (a) 精修真的把熱點抹掉／改掉了；(b) 裁判（2f 三個權重）在精修前的圖上是「樣本內」（訓練時看過這些圖），
#       對任何外觀改動都很脆，翻轉只代表外觀變了。
# 對照：同一批 1,500 張精修前的圖，各做兩種「一定不改標記」的改動，量裁判翻轉多少：
#   ramp＝整張加一個左亮右暗的線性亮度坡（左 +32、右 0，平均改 16 階，和 g1 平均改動 16.7 相當）；
#   blur＝高斯模糊 σ1.0（熱點仍在原位）。兩者都不動原本 ≤8 的黑像素。
#   對照的翻轉也很多 → 裁判太脆，翻轉量不出標記有沒有保住，只能靠看圖；對照翻轉很少、g1 翻很多 → g1 真的改了標記。
# 另外輸出目視用的「精修前／精修後」樣本：每一種各 4 張（2 張裁判說翻了、2 張沒翻，不夠就補），附裁判的熱點機率。
# 讀 gan2f/labelcheck_<cfg>/ 已存的圖與打分；寫 ctrl_ramp／ctrl_blur 子資料夾。印兩行：JSON、base64 npz。
import base64, csv, io, json, pathlib, subprocess, sys
import numpy as np, cv2
CFG = 'g1'
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
D = A / 'gan2f' / f'labelcheck_{CFG}'
rows = list(csv.DictReader(open(D / 'before' / 'manifest_IR.csv', encoding='utf-8')))
fields = list(rows[0].keys())
X = np.load(D / 'before' / 'crops_IR.npy'); Y = np.load(D / 'after' / 'crops_IR.npy')


def typ(r):
    return r['key'].split('/')[-1] if r['key'].startswith('synth') else ('real_hot' if r['label'] == 'hotspot' else 'real_normal')


tl = np.array([typ(r) for r in rows])


def probs(side):
    ps = []
    for s in '012':
        d = json.loads((D / f'{side}_s{s}.json').read_text(encoding='utf-8'))
        mp = {(k, int(e['obj'])): float(e['lp_cls'][1]) for k, lst in d.items() for e in lst}
        ps.append([mp[(r['key'], int(r['obj']))] for r in rows])
    return np.exp(np.array(ps)).mean(0)


def score_dir(name, arr):
    d = D / name; d.mkdir(exist_ok=True)
    np.save(d / 'crops_IR.npy', arr)
    with open(d / 'manifest_IR.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in rows:
            w.writerow(r)
    for s in '012':
        out = D / f'{name}_s{s}.json'
        if not out.exists():
            rc = subprocess.run([sys.executable, '-B', '-X', 'utf8', str(REL / 'src/spkit/classify_crops.py'), '--weights', str(A / 'arm2b_2f' / f'w_all_s{s}' / 'last.pt'),
                                 '--crops', str(d), '--mod', 'IR', '--out', str(out)], capture_output=True, text=True)
            if rc.returncode != 0:
                raise SystemExit('classify failed: ' + rc.stderr[-400:])
    return probs(name)


blk = X[:, 0] <= 8
ramp = np.linspace(32, 0, 80, dtype=np.float32)[None, None, :]
Rm = X.copy(); Rm[:, 0] = np.where(blk, X[:, 0], np.clip(X[:, 0].astype(np.float32) + ramp, 0, 255)).astype(np.uint8)
Bl = X.copy(); Bl[:, 0] = np.where(blk, X[:, 0], np.stack([cv2.GaussianBlur(im, (0, 0), 1.0) for im in X[:, 0]]))
pb, pa = probs('before'), probs('after')
pr, pbl = score_dir('ctrl_ramp', Rm), score_dir('ctrl_blur', Bl)
res = {'cfg': CFG, 'mean_abs_change': {'g1': round(float(np.abs(Y[:, 0].astype(int) - X[:, 0].astype(int)).mean()), 2),
                                       'ramp': round(float(np.abs(Rm[:, 0].astype(int) - X[:, 0].astype(int)).mean()), 2),
                                       'blur': round(float(np.abs(Bl[:, 0].astype(int) - X[:, 0].astype(int)).mean()), 2)}, 'flip': {}}
for t in sorted(set(tl)):
    m = tl == t; hot = t.startswith('pos') or t == 'real_hot'
    ok = (pb[m] >= 0.5) if hot else (pb[m] < 0.5)
    fl = lambda p: float(((ok) & ((p[m] < 0.5) if hot else (p[m] >= 0.5))).sum() / max(ok.sum(), 1))  # noqa: E731
    res['flip'][t] = {'n_ok_before': int(ok.sum()), 'g1': round(fl(pa), 3), 'ramp': round(fl(pr), 3), 'blur': round(fl(pbl), 3)}
print(json.dumps(res, ensure_ascii=False))
rng = np.random.default_rng(5)
ORDER = ['pos_V1', 'pos_V2', 'pos_cells', 'pos_substring', 'real_hot', 'neg_V1', 'neg_V2', 'neg_blob', 'neg_streak', 'real_normal']
sel, flipped = [], []
for t in ORDER:
    idx = np.where(tl == t)[0]; hot = t.startswith('pos') or t == 'real_hot'
    okb = (pb[idx] >= 0.5) if hot else (pb[idx] < 0.5)
    fla = (pa[idx] < 0.5) if hot else (pa[idx] >= 0.5)
    f_ = idx[okb & fla]; k_ = idx[okb & ~fla]
    a_ = list(rng.choice(f_, min(2, len(f_)), replace=False)); b_ = list(rng.choice(k_, 4 - len(a_), replace=False))
    for i in a_ + b_:
        sel.append(int(i)); flipped.append(bool(i in set(f_.tolist())))
bio = io.BytesIO()
np.savez_compressed(bio, before=X[sel, 0], after=Y[sel, 0], kind=tl[sel], p_before=pb[sel], p_after=pa[sel], flipped=np.array(flipped))
print(base64.b64encode(bio.getvalue()).decode())
