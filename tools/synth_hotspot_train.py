"""段 0 熱點：目標域資料生成（copy-paste 合成）＋ norm=image 小模型微調，依影格 4 折交叉得到段 0 分折外分數。

在 5090 上以檔案執行：<ROOT>\\envs\\py311\\python.exe -B -X utf8 <本檔> --out runs/synth_hotspot_r1 [--dry-run] [--max-steps 5]
為什麼（experiments.md 11/12–11/13）：所有失敗都指向同一個根因——段 0 這個目標域沒有任何標註。比賽官方主題點名「資料生成」。
做法：
- 異常圖樣：訓練集每個真熱點切片，在 norm 空間（同影像所有模組的中位數／MAD）取「相對模組自身中位數的正向殘差」，
  再加上 β×模組整體高出影像的量（整片偏熱的型態，例如旁路二極體子串）。依成因類別分層抽樣，各型態都有。
- 目標：段 0 的「確定正常」模組——norm=image 6 模型集成排名最低 80%、不在 B 的熱點、也不在任何公開量過的集合。
- 合成：原始灰階空間 x_new＝clip(x_t＋α×殘差×該影像尺度, 0, 254)（254＝段 0 偽彩色的飽和上限），只畫在模組像素；
  相對溫度特徵依貼上的量更新；同影格 EO 裂縫數沿用目標的。
- 訓練：起點 norm=image 第 8 輪；資料＝訓練集全部真切片＋（其他 3 折影格的）合成正樣本＋同一批目標原樣當負樣本；
  只用訓練集真標註與合成標籤，不用任何公開量測當標籤，所以 9 群、群內對照、參考點的檢驗都是獨立的。
輸出（不覆寫）：<out>/oof_scores.json（段 0 全部模組的分折外熱點機率）、fold{k}.pt、synthetic_fold{k}.npy、summary.json。
只用訓練標註、測試影像與我們自己的預測，不讀任何測試標註。
"""
import argparse
import collections
import json
import os
import pathlib
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
from spkit.train_cls import CLASSES, CropDS, Net, load_manifest, attach_norm  # noqa: E402
from spkit.ir_band_selection import anchor_threshold, select_band, select_vlm_band  # noqa: E402

BLACK = 8


def load(p):
    return json.loads(pathlib.Path(p).read_text(encoding='utf-8'))


def measured_and_B():
    det_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det = det_doc['pred']
    colored = {k: v['colored'] for k, v in det_doc['raw'].items()}
    cls = load(ROOT/'runs/submit/v5c/cls_ir.json'); rel_doc = load(ROOT/'runs/submit/v3/relhot_ir.json')
    vlm = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']
    v5c = load(ROOT/'runs/submit/v5c/submission.json'); v10 = load(ROOT/'runs/submit/v10/submission.json')
    chosen = lambda p: {(k, int(x['obj'])) for k, rows in p.items() for x in rows if x['p_det'] == 1.0}
    t = anchor_threshold(det, cls, colored, vlm, quantile=0.2)
    top = {cap: chosen(select_vlm_band(det, cls, rel_doc, colored, vlm, threshold=t, cnn_high=0.001, rel_max=0.5, cap=cap, min_size=100)[0])
           for cap in (400, 800, 1200)}
    low = chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.01, cnn_high=0.05)) | \
        chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.001, cnn_high=0.01))
    dis = {(k, i) for k, i in low if vlm[k][i] < t}
    v9c = chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.0, cnn_high=0.001, rel_min=0.5))
    st = {(k, int(i)) for k, i in load(ROOT/'runs/selftrain_seg0_r2/file3_candidates.json')['positions']}
    nb = load(ROOT/'runs/selftrain_seg0_r2/next_batch.json')
    rem321 = {(k, int(i)) for k, i in nb['remove']}; add100 = {(k, int(i)) for k, i in nb['add']}
    c210 = {(k, int(i)) for k, i in load(ROOT/'runs/featmodel_seg0_r1/c_batch_final.json')['add']}
    c05 = {(k, i) for k in det for i, o in enumerate(v5c[k]) if o['label'] == 'hotspot' and colored[k]}
    measured = c05 | low | top[1200] | v9c | st | add100 | rem321 | c210
    v10_hot = {(k, i) for k in det for i, o in enumerate(v10[k]) if o['label'] == 'hotspot'}
    st129 = st - dis - (top[1200] - top[400])
    H = ((v10_hot - dis) | st129 | add100) - rem321
    return measured | H


def residual(x, med, sc, rng):
    """訓練熱點切片（模組通道 uint8）→ norm 空間的異常殘差（float32，同尺寸）。"""
    xm = x.astype(np.float32)
    z = (xm - med) / sc
    inside = xm > BLACK
    if inside.sum() < 50:
        return None
    m = float(np.median(z[inside]))
    r = np.clip(z - m, 0, None) + rng.uniform(0.5, 1.0) * max(m, 0.0)
    r[~inside] = 0.0
    return r.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/synth_hotspot_r1')
    ap.add_argument('--base', default='runs/cls/ir_rect_noctx_norm_all/ep8.pt')
    ap.add_argument('--ens-scores', default='runs/research_20261112/scores_ens_seeds_e8e12.json')
    ap.add_argument('--n-syn', type=int, default=3000, help='每折合成正樣本數；負樣本用同一批目標原樣（數量相同）')
    ap.add_argument('--alpha', default='0.6,1.4'); ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--bs', type=int, default=512); ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--workers', type=int, default=8); ap.add_argument('--folds', type=int, default=4)
    ap.add_argument('--syn-weight', type=float, default=2.0); ap.add_argument('--anomaly-weight', type=float, default=8.0)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--max-steps', type=int, default=0); ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--cat-weights', default='hot_hidden_electrical:0.5,hot_diode_string:0.25,hot_panel_broken:0.15,hot_cell_crack:0.1',
                    help='各成因類別異常圖樣的抽樣機率，大致對齊段 0 的組成（v5c 段 0：隱裂電性 290、二極體 88、破損 52）')
    a = ap.parse_args()
    out = ROOT/a.out
    if out.exists() and not a.dry_run:
        raise SystemExit(f'refusing to overwrite {out}')
    rng = np.random.default_rng(a.seed); random.seed(a.seed); torch.manual_seed(a.seed)
    lo, hi = (float(v) for v in a.alpha.split(','))
    base_ck = torch.load(ROOT/a.base, map_location='cpu', weights_only=False)
    if base_ck.get('norm') != 'image' or not base_ck.get('no_context') or tuple(base_ck['crop_hw']) != (128, 80):
        raise SystemExit('base must be a module-only 128x80 classifier trained with --norm image')
    src_dir, tgt_dir = ROOT/'data/derived/crops_rect', ROOT/'runs/submit/v5c/crops_ir'
    src_arr_p, tgt_arr_p = str(src_dir/'crops_IR.npy'), str(tgt_dir/'crops_IR.npy')
    src_rows = load_manifest(src_dir/'manifest_IR.csv'); tgt_rows = load_manifest(tgt_dir/'manifest_IR.csv')
    attach_norm(src_rows, src_arr_p, 'IR'); attach_norm(tgt_rows, tgt_arr_p, 'IR')
    src_arr = np.load(src_arr_p, mmap_mode='r'); tgt_arr = np.load(tgt_arr_p, mmap_mode='r')
    # 異常圖樣
    pats = collections.defaultdict(list)
    for r in src_rows:
        if r['label'] != 'hotspot':
            continue
        med, sc = r['_norm'][0][0], r['_norm'][1][0]
        res = residual(np.asarray(src_arr[int(r['idx']), 0]), med, sc, rng)
        if res is not None and res.max() > 1.0:
            pats[r.get('cat') or 'unknown'].append(res)
    cats = sorted(pats)
    cw_in = {kv.split(':')[0]: float(kv.split(':')[1]) for kv in a.cat_weights.split(',') if kv}
    cat_p = np.array([cw_in.get(c, 0.0) for c in cats]); cat_p = cat_p / cat_p.sum() if cat_p.sum() > 0 else np.full(len(cats), 1 / len(cats))
    print('[setup] patterns by category:', {c: len(v) for c, v in pats.items()}, 'sampling p:', dict(zip(cats, np.round(cat_p, 3).tolist())), flush=True)
    # 目標與分折
    fold_of = load(ROOT/'runs/selftrain_seg0_r2/summary.json')['fold_of_frame']
    excluded = measured_and_B()
    ens = {(k, int(i)): float(v) for k, d in load(ROOT/a.ens_scores).items() for i, v in d.items()}
    seg_rows = [r for r in tgt_rows if r['key'] in fold_of]
    thr = float(np.quantile([ens[(r['key'], int(r['obj']))] for r in seg_rows], 0.8))
    targets = [r for r in seg_rows if (r['key'], int(r['obj'])) not in excluded and ens[(r['key'], int(r['obj']))] <= thr]
    print(f'[setup] seg0 modules={len(seg_rows)} excluded(measured or B)={len(excluded)} ens 80th pct={thr:.3f} targets={len(targets)}', flush=True)
    if a.dry_run:
        return
    out.mkdir(parents=True)
    src_y = np.array([CLASSES.index(r['label']) for r in src_rows])
    oof, logs = {}, []
    for f in range(a.folds):
        pool = [r for r in targets if fold_of[r['key']] != f]
        pick = [pool[j] for j in rng.choice(len(pool), size=min(a.n_syn, len(pool)), replace=False)]
        syn = np.zeros((2 * len(pick), 2, 128, 80), np.uint8); syn_rows = []
        for n, r in enumerate(pick):
            xt = np.asarray(tgt_arr[int(r['idx'])]).copy()
            med, sc = r['_norm'][0][0], r['_norm'][1][0]
            c = cats[rng.choice(len(cats), p=cat_p)]; pat = pats[c][rng.integers(len(pats[c]))]
            if rng.random() < 0.5:
                pat = pat[:, ::-1]
            if rng.random() < 0.5:
                pat = pat[::-1, :]
            add = rng.uniform(lo, hi) * pat * sc
            mod = xt[0].astype(np.float32); inside = mod > BLACK
            new = mod.copy(); new[inside] = np.clip(mod[inside] + add[inside], 0, 254)
            syn[2 * n, 0] = new.astype(np.uint8); syn[2 * n, 1] = xt[1]
            syn[2 * n + 1] = xt
            d_mean = float((new[inside] - mod[inside]).mean()) if inside.any() else 0.0
            d_p95 = float(np.percentile(new[inside], 95) - np.percentile(mod[inside], 95)) if inside.any() else 0.0
            im = float(new[inside].max() - np.median(new[inside])) if inside.any() else 0.0
            base_row = {k: v for k, v in r.items() if k != 'idx'}
            syn_rows.append(dict(base_row, idx=2 * n, label='hotspot', cat=c, rel_mean=f'{float(r["rel_mean"]) + d_mean:.2f}',
                                 rel_p95=f'{float(r["rel_p95"]) + d_p95:.2f}', intra_max=f'{im:.2f}'))
            syn_rows.append(dict(base_row, idx=2 * n + 1, label='solar_panel', cat=''))
        syn_p = out/f'synthetic_fold{f}.npy'; np.save(syn_p, syn)
        ds = torch.utils.data.ConcatDataset([CropDS(src_arr_p, src_rows, 'IR', True, 0.5, 'basic', True, norm='image'),
                                             CropDS(str(syn_p), syn_rows, 'IR', True, 0.5, 'basic', True, norm='image')])
        syn_y = np.array([CLASSES.index(r['label']) for r in syn_rows])
        w = np.r_[np.where(src_y == 0, 1.0, a.anomaly_weight), np.where(syn_y == 0, 1.0, 1.0) * a.syn_weight]
        sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=len(ds), replacement=True)
        dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, sampler=sampler, num_workers=a.workers, drop_last=True,
                                         persistent_workers=a.workers > 0, pin_memory=True)
        model = Net(base_ck['arch'], 1).cuda(); model.load_state_dict(base_ck['model'])
        cw = torch.tensor([1.0, a.anomaly_weight, a.anomaly_weight], device='cuda')
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
        total = max(a.epochs * len(dl), 1) if not a.max_steps else a.max_steps
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.1)
        step = 0
        for ep in range(a.epochs):
            model.train(); t0 = time.time(); tot = 0.0; nb = 0
            for x, feat, y, cc in dl:
                x, feat, y = x.cuda(non_blocking=True), feat.cuda(non_blocking=True), y.cuda(non_blocking=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    lc, _ = model(x, feat)
                loss = F.cross_entropy(lc.float(), y, weight=cw)
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()
                tot += loss.item(); nb += 1; step += 1
                if a.max_steps and step >= a.max_steps:
                    break
            msg = f'[fold {f} ep {ep + 1}/{a.epochs}] loss={tot / max(nb, 1):.4f} {time.time() - t0:.0f}s syn={len(pick)}'
            print(msg, flush=True); logs.append(msg)
            if a.max_steps and step >= a.max_steps:
                break
        held = [r for r in seg_rows if fold_of[r['key']] == f]
        dlh = torch.utils.data.DataLoader(CropDS(tgt_arr_p, held, 'IR', False, no_context=True, norm='image'), batch_size=1024,
                                          shuffle=False, num_workers=a.workers)
        model.eval(); ps = []
        with torch.no_grad():
            for x, feat, _, _ in dlh:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    lc, _ = model(x.cuda(non_blocking=True), feat.cuda(non_blocking=True))
                ps.append(F.softmax(lc.float(), 1)[:, CLASSES.index('hotspot')].cpu().numpy())
        for r, v in zip(held, np.concatenate(ps)):
            oof.setdefault(r['key'], {})[int(r['obj'])] = round(float(v), 6)
        torch.save({'model': model.state_dict(), 'arch': base_ck['arch'], 'in_chans': 1, 'no_context': True, 'crop_hw': [128, 80],
                    'norm': 'image', 'fold': f, 'base': a.base}, out/f'fold{f}.pt')
        print(f'[fold {f} done] held={len(held)}', flush=True)
        del model, opt, dl; torch.cuda.empty_cache()
    n_folds_all = len(set(fold_of.values()))
    if a.folds == n_folds_all and sum(len(v) for v in oof.values()) != len(seg_rows):
        raise SystemExit('out-of-fold scores do not cover every seg-0 module')  # 煙霧測試只跑部分折數時不檢查涵蓋率
    (out/'oof_scores.json').write_text(json.dumps(oof), encoding='utf-8')
    (out/'summary.json').write_text(json.dumps({'args': vars(a), 'patterns': {c: len(v) for c, v in pats.items()}, 'targets': len(targets),
                                                'logs': logs}, ensure_ascii=False, indent=1), encoding='utf-8')
    print('[done]', flush=True)


if __name__ == '__main__':
    main()
