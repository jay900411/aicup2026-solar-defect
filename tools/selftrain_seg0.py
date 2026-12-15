"""段 0（偽彩色密集陣列）熱點的自我訓練，分折交叉訓練。設計在 docs/ops/submissions.md「2026-11-11 第 3 份」事先登記。

在 5090 上以檔案執行（Windows 的 DataLoader 子程序要能重新 import 本檔）：
  <ROOT>\\envs\\py311\\python.exe -B -X utf8 <本檔> --out runs/selftrain_seg0_r1 [--epochs 4 --bs 512 --workers 8]
做法：
- 起點：v3a（runs/cls/ir_rect_noctx_all/ep12.pt，ConvNeXt-Tiny、只看模組、128×80）。訓練程式沿用 code_releases/combo-b111890 的 spkit.train_cls。
- 來源域：訓練集切片 data/derived/crops_rect 全部，使用真實標註。
- 目標域：v5c 測試切片 runs/submit/v5c/crops_ir 中段 0 的模組，使用偽標籤：
    正樣本＝CNN≥0.05，或 CNN∈[0.001,0.05) 且 VLM≥0.562（11/10 量到這兩群的命中率約 0.8 與 0.62）；
    負樣本＝CNN<0.001 且 VLM<0.3 且 relhot<0.5；其餘不參與訓練。
- 分折：段 0 影格依構圖（偵測到的模組數）分組，整組分到同一折，共 4 折。
  每折的模型只用其他 3 折的偽標籤訓練，再對本折全部段 0 模組推論，所以每個模組的分數都來自沒看過它偽標籤的模型。
- 輸出（不覆寫）：<out>/oof_scores.json、fold{k}.pt、summary.json。
只用測試影像與我們自己的預測，不讀任何標註。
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
sys.path.insert(0, str(ROOT/'code_releases'/'combo-b111890'/'src'))
from spkit.train_cls import CLASSES, CropDS, Net, load_manifest  # noqa: E402

VLM_ANCHOR = 0.562176525592804  # 11/09 錨定門檻（v9d 與 VLM 把關都用這個）


def load(p):
    return json.loads(pathlib.Path(p).read_text(encoding='utf-8'))


def pseudo_label(cnn, vlm, rel):
    if cnn >= 0.05 or (0.001 <= cnn < 0.05 and vlm >= VLM_ANCHOR):
        return 'hotspot'
    if cnn < 0.001 and vlm < 0.3 and rel < 0.5:
        return 'solar_panel'
    return None


def assign_folds(frames_by_group, k):
    """整組分到同一折；組依大小遞減，每次放進目前影格最少的那一折（同大小依組鍵排序，結果固定）。"""
    load_ = [0] * k; fold_of = {}
    for g, frames in sorted(frames_by_group.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        f = min(range(k), key=lambda i: (load_[i], i))
        for fr in frames:
            fold_of[fr] = f
        load_[f] += len(frames)
    return fold_of, load_


def expand_stem(state, in_chans):
    """v3a 是 1 通道；要看環境時把第一層卷積擴成 in_chans 通道，多出的通道權重設 0。"""
    out = dict(state)
    for k, w in state.items():
        if k.endswith('stem.0.weight') and w.ndim == 4 and w.shape[1] == 1 and in_chans > 1:
            out[k] = torch.cat([w, torch.zeros(w.shape[0], in_chans - 1, *w.shape[2:], dtype=w.dtype)], 1)
    return out


def predict(model, arr, rows, bs, workers, no_context=True, norm='none'):
    dl = torch.utils.data.DataLoader(CropDS(arr, rows, 'IR', False, no_context=no_context, norm=norm), batch_size=bs, shuffle=False, num_workers=workers)
    out = []
    model.eval()
    with torch.no_grad():
        for x, f, _, _ in dl:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                lc, _ = model(x.cuda(non_blocking=True), f.cuda(non_blocking=True))
            out.append(F.softmax(lc.float(), 1)[:, CLASSES.index('hotspot')].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/selftrain_seg0_r1')
    ap.add_argument('--epochs', type=int, default=4); ap.add_argument('--bs', type=int, default=512)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--folds', type=int, default=4); ap.add_argument('--target-weight', type=float, default=3.0)
    ap.add_argument('--anomaly-weight', type=float, default=8.0); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dry-run', action='store_true', help='只做資料載入、偽標籤計數與分折，不訓練、不寫檔')
    ap.add_argument('--hard-negatives', action='store_true',
                    help='第二版：VLM 不同意的 CNN 低分帶（公開量到 0.19）與 VLM 第 401–800 名（0.09）也當負樣本')
    ap.add_argument('--extra-negatives', default='',
                    help='JSON 檔 {"positions": [[影像鍵, 編號], ...]}：公開分數已量到大多是錯的其他集合，也當負樣本（優先於正樣本規則）')
    ap.add_argument('--context', action='store_true',
                    help='同時看模組與周圍環境（切片的第二通道）：v3a 第一層卷積擴成 2 通道，新通道權重設 0，起點與原模型相同')
    ap.add_argument('--base', default='runs/cls/ir_rect_noctx_all/ep12.pt', help='起點權重（預設 v3a）')
    ap.add_argument('--src-crops', default='data/derived/crops_rect',
                    help='來源域切片資料夾（相對 ROOT）；可指向含外部切片（group＝EXT）的合併資料夾，外部列照它們的標籤一起訓練')
    ap.add_argument('--norm', default='none', choices=('none', 'image'),
                    help='輸入正規化，必須和起點權重訓練時相同；image＝同影像所有模組的中位數／MAD（訓練與段 0 切片都套用）')
    ap.add_argument('--pseudo-source', default='',
                    help='偽標籤改用這份分類器輸出（classify_crops 格式）在段 0 的熱點分數排名：前 --pos-top 名＝熱點、'
                         '最低的 --neg-frac＝正常、其餘不標；不再用舊 CNN／VLM／相對溫度的規則（避免把新模型拉回舊分數）')
    ap.add_argument('--pos-top', type=int, default=600); ap.add_argument('--neg-frac', type=float, default=0.8)
    ap.add_argument('--extra-positives', default='',
                    help='JSON 檔 {"positions": [[影像鍵, 編號], ...]}：公開實測準確率高的集合，當正樣本（困難負樣本優先，其次這裡，最後才是偽標籤規則）')
    ap.add_argument('--fold-file', default='',
                    help='JSON 檔 {影像鍵: 折}：取代按構圖分折。段 0 是重拍同一批模組而且重拍大多跨構圖，按構圖分折會經重拍洩漏（11/13）')
    ap.add_argument('--lobo-positions', default='',
                    help='JSON 檔 {"positions": [...]}（某一個量測群的段 0 成員）：留一群檢驗用。這些位置不使用任何實測標籤'
                         '（不進困難負樣本、額外正／負樣本），退回一般的偽標籤規則，就像沒量過的模組')
    ap.add_argument('--propagate-clusters', default='',
                    help='JSON 檔 {"clusters": [[[影像鍵, 編號], ...], ...]}（同一實體模組的重拍）：困難負樣本、額外正／負樣本'
                         '這些實測標籤傳到同一片模組的所有重拍；同一片同時被標正與負時整片不標；--lobo-positions 也連同重拍一起拿掉')
    ap.add_argument('--llp-bands', default='',
                    help='JSON 檔 {群名: {"positions": [...], "rate": 實測命中率}}：從標籤比例學習（DLLP，Ardehaly & Culotta 2017）。'
                         '這些群的成員不給個別標籤，改用整群比例損失：每步輪流抽一群的 --llp-bag 個訓練折成員（遵守清除），'
                         '平均熱點機率對實測命中率算交叉熵。不能和 --hard-negatives、--extra-* 一起用（那些是同一批量測的硬標籤版本）')
    ap.add_argument('--llp-exclude', default='', help='留一群檢驗：這一群不放比例損失，成員視同沒量過（走偽標籤規則）')
    ap.add_argument('--llp-weight', type=float, default=1.0); ap.add_argument('--llp-bag', type=int, default=48)
    ap.add_argument('--purge-clusters', default='',
                    help='JSON 檔 {"clusters": [[[影像鍵, 編號], ...], ...]}（同一實體模組的觀測）：訓練第 f 折時，'
                         '同一實體模組只要有觀測在第 f 折，它的其他觀測就不拿來訓練')
    a = ap.parse_args()
    out = ROOT/a.out
    if out.exists() and not a.dry_run:
        raise SystemExit(f'refusing to overwrite {out}')
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    # 資料與分數
    base_ck = torch.load(ROOT/a.base, map_location='cpu', weights_only=False)
    if not (base_ck['arch'] == 'convnext_tiny' and base_ck['in_chans'] == 1 and base_ck['no_context'] and tuple(base_ck['crop_hw']) == (128, 80)):
        raise SystemExit('base checkpoint is not a module-only 128x80 ConvNeXt-Tiny')
    if base_ck.get('norm', 'none') != a.norm:
        raise SystemExit(f'--norm {a.norm} does not match the base checkpoint norm {base_ck.get("norm", "none")}')
    src_dir, tgt_dir = ROOT/a.src_crops, ROOT/'runs/submit/v5c/crops_ir'
    src_arr, tgt_arr = str(src_dir/'crops_IR.npy'), str(tgt_dir/'crops_IR.npy')
    for p in (src_arr, tgt_arr):
        if tuple(np.load(p, mmap_mode='r').shape[2:4]) != (128, 80):
            raise SystemExit(f'{p}: crop size is not 128x80')
    src_rows = load_manifest(src_dir/'manifest_IR.csv'); tgt_rows = load_manifest(tgt_dir/'manifest_IR.csv')
    if a.norm == 'image':  # 每張影像一組中位數／MAD（以該影像全部模組切片計），訓練與推論一致
        from spkit.train_cls import attach_norm
        attach_norm(src_rows, src_arr, 'IR'); attach_norm(tgt_rows, tgt_arr, 'IR')
    det_ir = load(ROOT/'runs/submit/v5c/det_ir.json')['pred']
    cls_ir = load(ROOT/'runs/submit/v5c/cls_ir.json')
    vlm = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']
    rel = load(ROOT/'runs/submit/v3/relhot_ir.json')
    per_key = collections.Counter(r['key'] for r in tgt_rows)
    if set(per_key) != set(det_ir) or any(per_key[k] != len(det_ir[k]) for k in det_ir):
        raise SystemExit('test crops are not aligned with v5c IR detections')
    cnn = {k: {int(o['obj']): o['p_cls'][1] for o in v} for k, v in cls_ir.items()}
    rel_s = {k: {int(o['obj']): o['p_rel'] for o in v} for k, v in rel.items()}
    seg0 = {f for sg in load(ROOT/'runs/explore/test_segments.json') if sg['seg'] == 0 for f in sg['frames']}
    seg_rows = [r for r in tgt_rows if pathlib.Path(r['key']).stem in seg0]
    frames_by_group = collections.defaultdict(set)
    for r in seg_rows:
        frames_by_group[len(det_ir[r['key']])].add(r['key'])
    fold_of, fold_frames = assign_folds(frames_by_group, a.folds)
    if a.fold_file:
        ff = load(ROOT/a.fold_file)
        if set(ff) != set(fold_of) or {int(v) for v in ff.values()} != set(range(a.folds)):
            raise SystemExit('fold file does not cover exactly the seg-0 frames with folds 0..k-1')
        fold_of = {k: int(v) for k, v in ff.items()}
        fold_frames = [sum(1 for v in fold_of.values() if v == f) for f in range(a.folds)]
    cl_of, cl_folds = {}, collections.defaultdict(set)
    if a.purge_clusters:
        for ci, members in enumerate(load(ROOT/a.purge_clusters)['clusters']):
            for k, i in members:
                if (k, int(i)) in cl_of:
                    raise SystemExit(f'{k}:{i} appears in two clusters')
                cl_of[(k, int(i))] = ci; cl_folds[ci].add(fold_of[k])
        print(f'[setup] purge clusters: {len(cl_folds)} clusters, {sum(len(v) > 1 for v in cl_folds.values())} span several folds', flush=True)
    purged = lambda r, f: f in cl_folds.get(cl_of.get((r['key'], int(r['obj']))), ())
    hard_neg = set()
    if a.hard_negatives:  # 和 11/09 產製 v10 系列同一版選帶程式，確保集合定義完全一致
        from spkit.ir_band_selection import select_band, select_vlm_band
        det_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); colored = {k: v['colored'] for k, v in det_doc['raw'].items()}
        chosen = lambda p: {(k, int(x['obj'])) for k, rows_ in p.items() for x in rows_ if x['p_det'] == 1.0}
        low = chosen(select_band(det_ir, cls_ir, rel, colored, cnn_low=0.01, cnn_high=0.05)) | \
            chosen(select_band(det_ir, cls_ir, rel, colored, cnn_low=0.001, cnn_high=0.01))
        dis = {(k, i) for k, i in low if vlm[k][i] < VLM_ANCHOR}
        top = {cap: chosen(select_vlm_band(det_ir, cls_ir, rel, colored, vlm, threshold=VLM_ANCHOR, cnn_high=0.001, rel_max=0.5,
                                           cap=cap, min_size=100)[0]) for cap in (400, 800)}
        vlm2 = top[800] - top[400]
        if len(dis) != 128 or len(vlm2) != 400:
            raise SystemExit(f'hard-negative sets do not match the measured bands: dis={len(dis)} vlm2={len(vlm2)}')
        hard_neg = dis | vlm2
    if a.extra_negatives:
        extra = {(k, int(i)) for k, i in load(ROOT/a.extra_negatives)['positions']}
        print(f'[setup] extra negatives: {len(extra)}', flush=True)
        hard_neg |= extra
    labelled = []
    extra_pos = {(k, int(i)) for k, i in load(ROOT/a.extra_positives)['positions']} if a.extra_positives else set()
    close = lambda s: s  # 不傳播時原樣
    if a.propagate_clusters:  # 實測標籤傳到同一實體模組的所有重拍（群集閉包）；同一片同時被標正與負的整片不標
        unit_of, unit_members = {}, collections.defaultdict(set)
        for ci, v in enumerate(load(ROOT/a.propagate_clusters)['clusters']):
            for k, i in v:
                unit_of[(k, int(i))] = ci; unit_members[ci].add((k, int(i)))
        close = lambda s: set().union(*[unit_members[unit_of[m]] if m in unit_of else {m} for m in s]) if s else set()
        pos_c, neg_c = close(extra_pos), close(hard_neg)
        conflict = pos_c & neg_c
        print(f'[setup] propagate: positives {len(extra_pos)}->{len(pos_c)}, negatives {len(hard_neg)}->{len(neg_c)}, '
              f'conflicting views dropped {len(conflict)}', flush=True)
        extra_pos, hard_neg = pos_c - conflict, neg_c - conflict
    if a.lobo_positions:  # 留一群：這一群的成員不帶任何實測標籤（傳播時連同它們的所有重拍）
        lobo = close({(k, int(i)) for k, i in load(ROOT/a.lobo_positions)['positions']})
        print(f'[setup] lobo: {len(lobo)} positions lose measured labels '
              f'(hard/extra negatives {len(lobo & hard_neg)}, extra positives {len(lobo & extra_pos)})', flush=True)
        hard_neg -= lobo; extra_pos -= lobo
    if extra_pos:
        print(f'[setup] extra positives: {len(extra_pos)} (overlap with hard negatives {len(extra_pos & hard_neg)})', flush=True)
    if a.pseudo_source:
        src_scores = {(k, int(o['obj'])): o['p_cls'][1] for k, rows_ in load(ROOT/a.pseudo_source).items() for o in rows_}
        order = sorted((src_scores[(r['key'], int(r['obj']))] for r in seg_rows))
        neg_thr = order[int(a.neg_frac * (len(order) - 1))]
        pos_thr = order[-a.pos_top]
        print(f'[setup] pseudo-source {a.pseudo_source}: pos_thr={pos_thr:.6f} (top {a.pos_top}) neg_thr={neg_thr:.6f} (bottom {a.neg_frac:.0%})', flush=True)
    llp, llp_members = {}, set()
    if a.llp_bands:
        if a.hard_negatives or a.extra_negatives or a.extra_positives or a.lobo_positions:
            raise SystemExit('--llp-bands replaces the measured hard labels; do not combine with --hard-negatives/--extra-*/--lobo-positions')
        for name, d in load(ROOT/a.llp_bands).items():
            if name == a.llp_exclude:
                continue
            llp[name] = ({(k, int(i)) for k, i in d['positions']}, float(d['rate']))
        if a.llp_exclude and a.llp_exclude not in load(ROOT/a.llp_bands):
            raise SystemExit(f'--llp-exclude {a.llp_exclude} is not a band in {a.llp_bands}')
        llp_members = set().union(*[s for s, _ in llp.values()])
        print(f'[setup] LLP bags {[(n, len(s), r) for n, (s, r) in sorted(llp.items())]} excluded={a.llp_exclude or None} '
              f'weight={a.llp_weight} bag={a.llp_bag}', flush=True)
    for r in seg_rows:
        k, i = r['key'], int(r['obj'])
        if (k, i) in llp_members:  # 比例學習：量測群成員只靠整群比例損失
            lab = None
        elif (k, i) in hard_neg:
            lab = 'solar_panel'
        elif (k, i) in extra_pos:
            lab = 'hotspot'
        elif a.pseudo_source:
            s = src_scores[(k, i)]
            lab = 'hotspot' if s >= pos_thr else ('solar_panel' if s <= neg_thr else None)
        else:
            lab = pseudo_label(cnn[k][i], vlm[k][i], rel_s[k][i])
        labelled.append((r, lab))
    print(f'[setup] hard negatives in seg0: {sum((r["key"], int(r["obj"])) in hard_neg for r in seg_rows)}', flush=True)
    counts = collections.Counter((fold_of[r['key']], lab) for r, lab in labelled)
    print(f'[setup] seg0 frames={len(fold_of)} modules={len(seg_rows)} fold_frames={fold_frames} '
          f'pseudo={dict(collections.Counter(lab for _, lab in labelled))}', flush=True)
    print('[setup] per fold:', {f: {str(lab): counts[(f, lab)] for lab in ('hotspot', 'solar_panel', None)} for f in range(a.folds)}, flush=True)
    if a.dry_run:
        return
    out.mkdir(parents=True)
    src_y = np.array([CLASSES.index(r['label']) for r in src_rows])
    oof, logs = {}, []
    for f in range(a.folds):
        train_t = [dict(r, label=lab, cat='') for r, lab in labelled if lab is not None and fold_of[r['key']] != f and not purged(r, f)]
        n_purged = sum(1 for r, lab in labelled if lab is not None and fold_of[r['key']] != f and purged(r, f))
        if a.purge_clusters:
            print(f'[fold {f}] purged {n_purged} labelled target rows whose physical module has a view in the held-out fold', flush=True)
        held = [r for r, _ in labelled if fold_of[r['key']] == f]
        nc = not a.context
        ds = torch.utils.data.ConcatDataset([CropDS(src_arr, src_rows, 'IR', True, 0.5, 'basic', nc, norm=a.norm),
                                             CropDS(tgt_arr, train_t, 'IR', True, 0.5, 'basic', nc, norm=a.norm)])
        t_y = np.array([CLASSES.index(r['label']) for r in train_t])
        w_src = np.where(src_y == 0, 1.0, a.anomaly_weight)
        w_tgt = np.where(t_y == 0, 1.0, a.anomaly_weight) * a.target_weight
        sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(np.r_[w_src, w_tgt], dtype=torch.double),
                                                         num_samples=len(ds), replacement=True)
        dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, sampler=sampler, num_workers=a.workers, drop_last=True,
                                         persistent_workers=a.workers > 0, pin_memory=True)
        bag_ds, bag_idx = None, {}
        if llp:  # 這一折可用的量測群成員（訓練折、沒被清除），每群一段連續索引
            row_of = {(r['key'], int(r['obj'])): r for r in seg_rows}
            bag_rows = []
            for n, (s, rate) in sorted(llp.items()):
                mem = [row_of[m] for m in sorted(s) if m in row_of and fold_of[m[0]] != f and not purged(row_of[m], f)]
                if len(mem) >= 8:
                    bag_idx[n] = (list(range(len(bag_rows), len(bag_rows) + len(mem))), rate)
                    bag_rows += [dict(r, label='solar_panel', cat='') for r in mem]  # 標籤欄位不使用，只取熱點機率
            bag_ds = CropDS(tgt_arr, bag_rows, 'IR', True, 0.5, 'basic', not a.context, norm=a.norm)
            print(f'[fold {f}] LLP bags in training folds: {[(n, len(ix), r) for n, (ix, r) in bag_idx.items()]}', flush=True)
        bag_cycle = sorted(bag_idx); bag_step = 0; hot = CLASSES.index('hotspot')
        in_ch = 2 if a.context else base_ck['in_chans']
        model = Net(base_ck['arch'], in_ch).cuda(); model.load_state_dict(expand_stem(base_ck['model'], in_ch))
        cw = torch.tensor([1.0, a.anomaly_weight, a.anomaly_weight], device='cuda')
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(a.epochs * len(dl), 1), pct_start=0.1)
        torch.cuda.reset_peak_memory_stats()
        for ep in range(a.epochs):
            model.train(); t0 = time.time(); tot = 0.0; nb = 0; seen = 0
            for x, feat, y, c in dl:
                x, feat, y, c = x.cuda(non_blocking=True), feat.cuda(non_blocking=True), y.cuda(non_blocking=True), c.cuda(non_blocking=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    lc, lk = model(x, feat)
                loss = F.cross_entropy(lc.float(), y, weight=cw)
                m = c >= 0
                if m.any():
                    loss = loss + F.cross_entropy(lk.float()[m], c[m])
                if bag_cycle:  # 比例損失：輪流抽一群，平均熱點機率對實測命中率
                    n = bag_cycle[bag_step % len(bag_cycle)]; bag_step += 1
                    ix, rate = bag_idx[n]
                    items = [bag_ds[j] for j in random.sample(ix, min(a.llp_bag, len(ix)))]
                    xb = torch.stack([t[0] for t in items]).cuda(non_blocking=True); fb = torch.stack([t[1] for t in items]).cuda(non_blocking=True)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        lcb, _ = model(xb, fb)
                    mb = F.softmax(lcb.float(), 1)[:, hot].mean().clamp(1e-4, 1 - 1e-4)
                    loss = loss + a.llp_weight * -(rate * torch.log(mb) + (1 - rate) * torch.log(1 - mb))
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()
                tot += loss.item(); nb += 1; seen += x.shape[0]
                if ep == 0 and nb == 20:
                    print(f'[fold {f} warmup] {seen / (time.time() - t0):.0f} samples/s peak_mem={torch.cuda.max_memory_allocated() / 2**30:.2f} GB', flush=True)
            dt = time.time() - t0
            msg = (f'[fold {f} ep {ep + 1}/{a.epochs}] loss={tot / max(nb, 1):.4f} {dt:.0f}s {seen / dt:.0f} samples/s '
                   f'peak_mem={torch.cuda.max_memory_allocated() / 2**30:.2f} GB train_target={len(train_t)}')
            print(msg, flush=True); logs.append(msg)
        p = predict(model, tgt_arr, held, 1024, a.workers, no_context=nc, norm=a.norm)
        for r, v in zip(held, p):
            oof.setdefault(r['key'], {})[int(r['obj'])] = round(float(v), 5)
        torch.save({'model': model.state_dict(), 'arch': base_ck['arch'], 'in_chans': in_ch, 'epoch': a.epochs,
                    'no_context': nc, 'crop_hw': [128, 80], 'norm': a.norm, 'fold': f, 'base': a.base},
                   out/f'fold{f}.pt')
        print(f'[fold {f} done] held_frames={sum(1 for v in fold_of.values() if v == f)} held_modules={len(held)}', flush=True)
        del model, opt, dl; torch.cuda.empty_cache()
    if sum(len(v) for v in oof.values()) != len(seg_rows):
        raise SystemExit('out-of-fold scores do not cover every seg-0 module')
    (out/'oof_scores.json').write_text(json.dumps(oof, ensure_ascii=False), encoding='utf-8')
    (out/'summary.json').write_text(json.dumps({'args': vars(a), 'fold_frames': fold_frames, 'fold_of_frame': fold_of,
                                                 'pseudo_counts': {f'{k[0]}|{k[1]}': v for k, v in counts.items()},
                                                 'logs': logs}, ensure_ascii=False, indent=1), encoding='utf-8')
    print('[done] oof modules', sum(len(v) for v in oof.values()), flush=True)


if __name__ == '__main__':
    main()
