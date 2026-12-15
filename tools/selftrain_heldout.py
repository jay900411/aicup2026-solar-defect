"""沒標註的自適應（11/19 02:23 登記）：在留一航次量測工具上，用留出航次沒標註的段 0 式成像切片做自我訓練，再用真標註判讀。

在 5090 上以檔案執行（Windows 的 DataLoader 子程序要能重新 import 本檔）：
  <ROOT>\\envs\\py311\\python.exe -B -X utf8 <本檔> --base runs/cls/<留一航次模型>/ep12.pt --heldout G02 --out runs/research_20261119/selftrain/<tag>
做法：
- 起點：留一航次模型（--base；用其他 11 個航次訓練）。
- 來源：--src-crops（預設 data/derived/crops_rect）裡留出航次以外的列，用真標註。
- 目標：--tgt-crops（預設 data/derived/crops_rect_simhe_c4）裡留出航次的列；標註欄位一律不用。
- 偽標註：起點模型在目標上的熱點 log 機率，最高 --pos-frac 標熱點、最低 --neg-frac 標正常（spkit.selftrain_utils.pseudo_labels）。
- 交叉擬合：目標影格分 --folds 折；每折用「來源真標註＋其他折的偽標註」從起點微調，再對本折打分（float32 推論，不捨入）。
- 輸出（不覆寫）：<out>/base_lp.json、oof_lp.json（鍵「影格 stem|obj」→ 熱點 log 機率）、summary.json。
判讀另由判讀程式用真標註做（本檔只讀標註欄位來挑來源列的類別，不讀目標的標註）。
"""
import argparse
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
sys.path.insert(0, str(ROOT/'code'/'src'))
from spkit.train_cls import CLASSES, CropDS, Net, load_manifest  # noqa: E402
from spkit.data.splits import load_groups  # noqa: E402
from spkit.selftrain_utils import frame_folds, pseudo_labels  # noqa: E402

HOT = CLASSES.index('hotspot')


def make_ds(arr, rows, train, ck):
    return CropDS(arr, rows, 'IR', train, 0.5, 'basic', ck.get('no_context', True), norm=ck.get('norm', 'none'),
                  no_feat=ck.get('no_feat', False), hflip=ck.get('hflip', True), vflip=ck.get('vflip', True))


def predict_lp(model, arr, rows, ck, workers):
    """float32 推論（不用 bf16 自動混合精度，避免 logit 被量化成同分），回傳熱點 log 機率。"""
    dl = torch.utils.data.DataLoader(make_ds(arr, rows, False, ck), batch_size=512, shuffle=False, num_workers=workers)
    out = []
    model.eval()
    with torch.no_grad():
        for x, f, _, _ in dl:
            lc, _ = model(x.cuda(non_blocking=True).float(), f.cuda(non_blocking=True).float())
            out.append(F.log_softmax(lc.float(), 1)[:, HOT].cpu().numpy().astype(np.float64))
    return np.concatenate(out) if out else np.zeros(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True); ap.add_argument('--heldout', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--src-crops', default='data/derived/crops_rect'); ap.add_argument('--tgt-crops', default='data/derived/crops_rect_simhe_c4')
    ap.add_argument('--groups', default='data/supplement/SolarDefectDataset_supplement/train_groups.csv')
    ap.add_argument('--pos-frac', type=float, default=0.02); ap.add_argument('--neg-frac', type=float, default=0.5)
    ap.add_argument('--folds', type=int, default=4); ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--bs', type=int, default=128); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--anomaly-weight', type=float, default=8.0); ap.add_argument('--target-weight', type=float, default=3.0)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    out = ROOT/a.out
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    ck = torch.load(ROOT/a.base, map_location='cpu', weights_only=False)
    groups = load_groups(str(ROOT/a.groups))
    src_dir, tgt_dir = ROOT/a.src_crops, ROOT/a.tgt_crops
    src_arr, tgt_arr = str(src_dir/'crops_IR.npy'), str(tgt_dir/'crops_IR.npy')
    src_rows = [r for r in load_manifest(src_dir/'manifest_IR.csv') if groups.get(r['frame'], r.get('group', '')) != a.heldout]
    tgt_all = load_manifest(tgt_dir/'manifest_IR.csv')
    tgt_rows = [dict(r, label='solar_panel', cat='') for r in tgt_all if groups.get(r['frame'], r.get('group', '')) == a.heldout]  # 目標標註遮掉
    if not tgt_rows or any(groups.get(r['frame'], r.get('group', '')) == a.heldout for r in src_rows):
        raise SystemExit('bad split: no target rows or held-out flight leaked into source')
    kof = lambda r: f"{r['frame']}|{int(r['obj'])}"  # noqa: E731
    model = Net(ck['arch'], ck['in_chans']).cuda(); model.load_state_dict(ck['model'])
    base = predict_lp(model, tgt_arr, tgt_rows, ck, a.workers)
    base_lp = {kof(r): float(v) for r, v in zip(tgt_rows, base)}
    lab = pseudo_labels(base_lp, a.pos_frac, a.neg_frac)
    fold_of = frame_folds([r['frame'] for r in tgt_rows], a.folds, a.seed)
    print(f'[setup] heldout={a.heldout} src={len(src_rows)} tgt={len(tgt_rows)} pseudo_pos={sum(v == "hotspot" for v in lab.values())} '
          f'pseudo_neg={sum(v == "solar_panel" for v in lab.values())} folds={a.folds}', flush=True)
    del model; torch.cuda.empty_cache()
    out.mkdir(parents=True)
    (out/'base_lp.json').write_text(json.dumps(base_lp), encoding='utf-8')
    src_y = np.array([CLASSES.index(r['label']) for r in src_rows])
    oof, logs = {}, []
    for f in range(a.folds):
        train_t = [dict(r, label=lab[kof(r)], cat='') for r in tgt_rows if lab[kof(r)] is not None and fold_of[r['frame']] != f]
        held = [r for r in tgt_rows if fold_of[r['frame']] == f]
        ds = torch.utils.data.ConcatDataset([make_ds(src_arr, src_rows, True, ck), make_ds(tgt_arr, train_t, True, ck)])
        t_y = np.array([CLASSES.index(r['label']) for r in train_t])
        w = np.r_[np.where(src_y == 0, 1.0, a.anomaly_weight), np.where(t_y == 0, 1.0, a.anomaly_weight) * a.target_weight]
        sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=len(ds), replacement=True)
        dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, sampler=sampler, num_workers=a.workers, drop_last=True,
                                         persistent_workers=a.workers > 0, pin_memory=True)
        model = Net(ck['arch'], ck['in_chans']).cuda(); model.load_state_dict(ck['model'])
        cw = torch.tensor([1.0, a.anomaly_weight, a.anomaly_weight], device='cuda')
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(a.epochs * len(dl), 1), pct_start=0.1)
        for ep in range(a.epochs):
            model.train(); t0 = time.time(); tot = 0.0; nb = 0
            for x, feat, y, c in dl:
                x, feat, y, c = x.cuda(non_blocking=True), feat.cuda(non_blocking=True), y.cuda(non_blocking=True), c.cuda(non_blocking=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    lc, lk = model(x, feat)
                loss = F.cross_entropy(lc.float(), y, weight=cw)
                m = c >= 0
                if m.any():
                    loss = loss + F.cross_entropy(lk.float()[m], c[m])
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()
                tot += loss.item(); nb += 1
            msg = f'[fold {f} ep {ep + 1}/{a.epochs}] loss={tot / max(nb, 1):.4f} {time.time() - t0:.0f}s train_target={len(train_t)}'
            print(msg, flush=True); logs.append(msg)
        p = predict_lp(model, tgt_arr, held, ck, a.workers)
        for r, v in zip(held, p):
            oof[kof(r)] = float(v)
        del model, opt, dl; torch.cuda.empty_cache()
    if len(oof) != len(tgt_rows):
        raise SystemExit('out-of-fold scores do not cover every target row')
    (out/'oof_lp.json').write_text(json.dumps(oof), encoding='utf-8')
    (out/'summary.json').write_text(json.dumps({'args': vars(a), 'n_src': len(src_rows), 'n_tgt': len(tgt_rows), 'logs': logs,
                                                'pseudo': {'pos': sum(v == 'hotspot' for v in lab.values()), 'neg': sum(v == 'solar_panel' for v in lab.values())}},
                                               ensure_ascii=False, indent=1), encoding='utf-8')
    print('[done] oof rows', len(oof), flush=True)


if __name__ == '__main__':
    main()
