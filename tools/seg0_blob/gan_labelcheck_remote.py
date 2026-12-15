# 經 stdin 送到 5090（只讀＋寫在 gan2f/labelcheck_<cfg>/）：精修後「標記還對不對」的逐張檢查（12/01：確認精修後的圖仍符合原本的標記）。
# 每一種合成切片各抽 150 張（pos_V1 框住型、pos_V2 影子型、pos_cells 成群亮格、pos_substring 長條；neg_V1 原板、neg_V2 只有暗帶、neg_blob 圓團、neg_streak 短條），
#   另抽訓練集真實熱點 150、真實正常 150；用產生器精修第 0 通道（原本 ≤8 的黑像素不動）。
# 逐張量（第 0 通道）：對比＝最大值−中位數；正例「對比保留」＝精修後÷精修前；負例「加亮」＝同一個比值；
#   熱區＝≥ 中位數＋0.5×(最大值−中位數) 的像素，正例比精修前後熱區的 IoU。
# 功能檢查：2f 臂三個全資料權重（沒看過精修圖）分別打精修前、後兩份，三種子 log p 平均，算合成正例對負例、真實熱點對正常的 AUC。
# 判讀門檻見 docs/spec/gan-refiner-seg0.md「標記保留（逐張）」，看 g1 結果前寫定。印出一行 JSON；樣本存 labelcheck_<cfg>/samples.npz。
# 12/01 修訂（看 g1 前）：逐張關卡改用「2f 判斷有沒有翻轉」（flip）；像素的對比比值與熱區 IoU 只報、不當關卡——
#   診斷圖（labelcheck_mask_view.py）顯示半高法被大片緩坡主導、局部殘差法被模組邊框亮線主導，量到的不是熱點本身。
import csv, json, pathlib, subprocess, sys
import numpy as np, torch
CFG = '__CFG__'
N = 150
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
OUTD = A / 'gan2f' / f'labelcheck_{CFG}'
if (OUTD / 'DONE').exists():
    raise SystemExit('exists: ' + str(OUTD))
m = json.loads((A / 'gan2f' / CFG / 'metrics.json').read_text(encoding='utf-8'))['cfg']
src = (REL / 'gan_refine_2f.py').read_text(encoding='utf-8')
ns = {}
exec('import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n' + src[src.index('class ResBlock'):src.index('def d_net')], ns)
G = ns['Gen'](m['ngf'], m['nb']).cuda(); G.load_state_dict(torch.load(A / 'gan2f' / CFG / 'G_ema.pt', map_location='cuda')); G.eval()
sim = np.load(A / 'merged2f_s61' / 'crops_IR.npy', mmap_mode='r')
rows = list(csv.DictReader(open(A / 'merged2f_s61' / 'manifest_IR.csv', encoding='utf-8')))
fields = list(rows[0].keys())


def typ(r):
    if r['key'].startswith('synth'):
        return r['key'].split('/')[-1]
    return 'real_hot' if r['label'] == 'hotspot' else 'real_normal'


TYPES = ['pos_V1', 'pos_V2', 'pos_cells', 'pos_substring', 'neg_V1', 'neg_V2', 'neg_blob', 'neg_streak', 'real_hot', 'real_normal']
by = {t: [] for t in TYPES}
for i, r in enumerate(rows):
    t = typ(r)
    if t in by:
        by[t].append(i)
rng = np.random.default_rng(11)
pick = {t: sorted(rng.choice(by[t], N, replace=False).tolist()) for t in TYPES}
order = [i for t in TYPES for i in pick[t]]; tlab = [t for t in TYPES for _ in pick[t]]
X = np.stack([np.asarray(sim[i]) for i in order])  # [n,2,128,80]
with torch.no_grad():
    x8 = torch.from_numpy(np.ascontiguousarray(X[:, 0])).cuda(); x = (x8.float() / 127.5 - 1.0).unsqueeze(1)
    y = torch.cat([G(x[j:j + 256]) for j in range(0, len(x), 256)]); y = torch.where((x8 <= 8).unsqueeze(1), x, y)
    Y0 = ((y.squeeze(1) + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
Xa = X.copy(); Xa[:, 0] = Y0


def stats(img):
    f = img.astype(np.float32); med = float(np.median(f)); mx = float(f.max())
    return mx - med, f >= med + 0.5 * (mx - med)


per = {t: {'ratio': [], 'iou': []} for t in TYPES}
for k in range(len(order)):
    cb, mb = stats(X[k, 0]); ca, ma = stats(Xa[k, 0])
    per[tlab[k]]['ratio'].append(ca / max(cb, 1.0))
    inter = float((mb & ma).sum()); uni = float((mb | ma).sum())
    per[tlab[k]]['iou'].append(inter / uni if uni else 1.0)
OUTD.mkdir(parents=True, exist_ok=True)
for side, arr in (('before', X), ('after', Xa)):
    d = OUTD / side; d.mkdir(exist_ok=True)
    np.save(d / 'crops_IR.npy', arr)
    with open(d / 'manifest_IR.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for n, i in enumerate(order):
            r = dict(rows[i]); r['idx'] = str(n); w.writerow(r)
lp = {'before': [], 'after': []}
pr = {'before': [], 'after': []}  # 三種子各自的熱點機率（翻轉判讀用三種子平均機率）
for side in ('before', 'after'):
    for s in '012':
        out = OUTD / f'{side}_s{s}.json'
        rc = subprocess.run([sys.executable, '-B', '-X', 'utf8', str(REL / 'src/spkit/classify_crops.py'), '--weights', str(A / 'arm2b_2f' / f'w_all_s{s}' / 'last.pt'),
                             '--crops', str(OUTD / side), '--mod', 'IR', '--out', str(out)], capture_output=True, text=True)
        if rc.returncode != 0:
            raise SystemExit('classify failed: ' + rc.stderr[-500:])
        d = json.loads(out.read_text(encoding='utf-8'))
        mp = {}
        for k, lst in d.items():
            for e in lst:
                mp[(k, int(e['obj']))] = float(e['lp_cls'][1])
        lp[side].append([mp[(rows[i]['key'], int(rows[i]['obj']))] for i in order])
    pr[side] = np.exp(np.array(lp[side])).mean(0)
    lp[side] = np.mean(np.array(lp[side]), 0)


def auc(pos, neg):
    v = np.concatenate([pos, neg]); r = v.argsort().argsort().astype(float) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


tl = np.array(tlab)
sp = np.isin(tl, ['pos_V1', 'pos_V2', 'pos_cells', 'pos_substring']); sn = np.isin(tl, ['neg_V1', 'neg_V2', 'neg_blob', 'neg_streak'])
rh = tl == 'real_hot'; rn = tl == 'real_normal'
res = {'cfg': CFG, 'n_per_type': N, 'types': {}}
for t in TYPES:
    r_ = np.array(per[t]['ratio']); i_ = np.array(per[t]['iou']); msk = tl == t
    hot_t = t.startswith('pos') or t == 'real_hot'
    ok_b = (pr['before'][msk] >= 0.5) if hot_t else (pr['before'][msk] < 0.5)        # 精修前 2f 判對的
    flip = (pr['after'][msk] < 0.5) if hot_t else (pr['after'][msk] >= 0.5)          # 精修後翻到另一邊
    res.setdefault('flip', {})[t] = {'n_correct_before': int(ok_b.sum()), 'frac_flipped': round(float((ok_b & flip).sum() / max(ok_b.sum(), 1)), 3)}
    res['types'][t] = {'ratio_median': round(float(np.median(r_)), 3), 'frac_ratio_lt_0.5': round(float((r_ < 0.5).mean()), 3),
                       'frac_ratio_gt_1.5': round(float((r_ > 1.5).mean()), 3), 'iou_median': round(float(np.median(i_)), 3),
                       'frac_iou_lt_0.3': round(float((i_ < 0.3).mean()), 3),
                       'lp_before_median': round(float(np.median(lp['before'][msk])), 3), 'lp_after_median': round(float(np.median(lp['after'][msk])), 3)}
res['auc_synth_before'] = round(auc(lp['before'][sp], lp['before'][sn]), 4); res['auc_synth_after'] = round(auc(lp['after'][sp], lp['after'][sn]), 4)
res['auc_real_before'] = round(auc(lp['before'][rh], lp['before'][rn]), 4); res['auc_real_after'] = round(auc(lp['after'][rh], lp['after'][rn]), 4)
sel = [k for t in TYPES for k in np.where(tl == t)[0][:3]]
np.savez_compressed(OUTD / 'samples.npz', before=X[sel, 0], after=Xa[sel, 0], kind=tl[sel])
(OUTD / 'result.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
(OUTD / 'DONE').write_text('ok', encoding='utf-8')
print(json.dumps(res, ensure_ascii=False))
