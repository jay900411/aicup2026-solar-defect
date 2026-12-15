"""e 版（查核發現 d 版對每個保留的記號都畫一樣深、沒和原本比，熱點裡的 659 塊有 366 塊（310 列）修後反而更深，原本淡淡的小點變成明顯暗點，超出要修的範圍）：
 熱點裡的記號若修後不會變淡（目標深度 ≥ 原本深度 − 3 灰階）就整塊不動、維持 h7，只淡化原本比目標深的（跳色 4 那種）。方框照 d 版（方框深淺要一致，原本太淡的方框也拉到同一深淺）。
5090：h7 試跑輸出——直接從影像找熱點附近的「細小暗記號」（方框、暗點、GAN 自己畫的暗條），統一淡化成一樣淡的形狀。
d 版（c 版只改通過逐張檢查的列；h7 沒通過的 9 個熱點列畫的是 2f 原圖＋曲線，暗框沒被修——d 版對這些列用 2f 原圖做同樣的修框、精修圖換成「2f 原圖＋修框」並把旗標設為通過（只為了讓修框貼上，GAN 輸出照舊不用）；另寫 metrics.json：閘門沿用 h7（GAN 本身的檢查 0.994／1.0），註明事後改了什麼）。
c 版（b 版的離板邊距離沒把影像外框算成板邊——拉正後模組填滿整張，板邊就是影像邊；改成先在外面補一圈板外再算距離）。
b 版（12/04 診斷：a 版多改的 659 列裡約一半把「板子邊緣的暗線」也補平了，超出要修的範圍）：
 記號連通塊有一半以上像素離板邊 < 8 px → 視為板邊暗線，整塊不動；
 但若碰到 2f 方框區（熱點層 < −2 的像素 ≥ 20 個所圍出的方框，閉運算、填洞、外擴 2 px），只改方框區裡的部分（方框貼著板邊也照修，板邊其他段不動）。
12/04 目視：淡框 40／70 的框完全看不到，跳色 4 的暗條卻沒被淡化（跳色 4 的暗條在亮區裡、熱點層幾乎沒有負值，舊做法抓不到）。
不重訓、不排除。每個熱點列：
 1. 熱點附近＝熱點層 |值|>2 的區域外擴 4 px，且離板邊 ≥3 px；
 2. 暗記號＝該區內套色後灰階的黑帽（9×9 橢圓閉運算減原圖）> 25 的像素，連通塊面積 ≥ 6；
 3. 記號區（閉運算 5×5、填洞、外擴 1 px）用周圍像素平滑補平（TELEA；板外先填板內中位數）；
 4. 加回每個記號「外圈 3 px」的形狀（方框留框、暗點變淡圈、細條整條），σ 0.7 柔化，深淺用套色後顏色差 TDE 決定（白光上和橘色上一樣淡）；
 5. 反查曲線寫回，只改記號區；其餘像素、其餘列與 h7 逐位元組相同。
argv：TDE 輸出資料夾名。"""
import hashlib, json, pathlib, shutil, sys
import numpy as np
R = pathlib.Path(sys.executable).resolve().parents[2]
pkg = R/'code_releases/aicup_solar_v23_8ed4c41'; tools = pkg/'code/tools'
sys.path[:0] = [str(R/'code_releases/vlmhn-5bd76ec/src'), str(R/'envs/vlm_adapter_libs_0171'), str(tools)]
import cv2
from spkit.data.ironbow import IronbowLUT
import hot_gan_colour_v2 as hgc2
TDE, BH_T, MINA, EDGE, EFRAC, MINM, TOL = float(sys.argv[1]), 25.0, 6, 8.0, 0.5, 20, 3.0
A = R/'runs/synth_keep/aicup_synth'; sd = A/'vlm2f_g1'; src = A/'hot_gan_colour/h7_smoke'; dst = A/'hot_gan_colour'/sys.argv[2]
assert not dst.exists(), f'{dst.name} already exists'
rows = json.loads((sd/'manifest.json').read_bytes())['rows']
tfs = json.loads((src/'refined/transforms.json').read_bytes()); surv = json.loads((src/'survival_hot.json').read_bytes()); surv_out = json.loads((src/'survival_hot.json').read_bytes()); failed_fixed = []
assert tfs.get('__meta__', {}).get('order') == 'local_then_curve'
hl = np.load(A/'vlm2f_g1_masks/layers.npz')['hot']
lut = IronbowLUT.load(str(R/'data/derived/ironbow_lut.json'), fast=True); lut.mode = 'nearest'
pal = np.asarray(lut.colorize(np.arange(256, dtype=np.uint8).reshape(16, 16), jpeg_quality=100, sampling='444', chroma_down=1), np.float32).reshape(256, 3)
DOFV = np.array([next((d for d in range(1, v + 1) if np.linalg.norm(pal[v] - pal[v - d]) >= TDE), v) for v in range(256)], np.float32)
print('gray drop for colour diff', TDE, 'at v=120/170/220/245:', [float(DOFV[v]) for v in (120, 170, 220, 245)], flush=True)
(dst/'refined').mkdir(parents=True)
K9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
def fill_holes(m):
    h, w = m.shape; pad = np.zeros((h + 2, w + 2), np.uint8); pad[1:-1, 1:-1] = m.astype(np.uint8)*255
    ff = pad.copy(); mask = np.zeros((h + 4, w + 4), np.uint8); cv2.floodFill(ff, mask, (0, 0), 128); return ff[1:-1, 1:-1] != 128
mod = []; same = 0
for r in rows:
    nm = f'{int(r["row"]):05d}.png'; s_ = src/'refined'/nm; d_ = dst/'refined'/nm
    if r['label'] == 'hotspot':
        xl = cv2.imread(str(s_), cv2.IMREAD_GRAYSCALE); g = cv2.imread(str(sd/r['frame']), cv2.IMREAD_GRAYSCALE); x = hgc2.rect_gray(g, r['quad'], np, cv2)
        gan_ok = bool(surv[nm]['pass'])
        if not gan_ok: xl = x.copy()   # 沒通過：畫出來的是 2f 原圖＋曲線 → 在 2f 原圖上修
        tab = np.asarray(tfs[r['frame']]['table'], np.uint8); inb = x > 8; y = tab[np.where(x <= 8, x, np.clip(xl, 9, 255)).astype(np.uint8)]
        lay = hl[int(r['row'])].astype(np.float32)
        ed = cv2.distanceTransform(np.pad(inb.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]   # 離板外或影像邊的距離
        roi = (cv2.dilate((np.abs(lay) > 2).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & inb
        base = y.copy(); base[~inb] = np.uint8(np.median(y[inb])) if inb.any() else 0
        bh = cv2.morphologyEx(base, cv2.MORPH_CLOSE, K9).astype(np.float32) - base.astype(np.float32)
        art = roi & (bh > BH_T)
        M = (lay < -2) & inb; SqM = np.zeros_like(M)
        if M.sum() >= MINM:
            SqM = (cv2.dilate(fill_holes(cv2.morphologyEx(M.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & inb
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(art.astype(np.uint8), 8)
        keep = np.zeros_like(art); keep_sq = np.zeros_like(art); n_sq = n_in = n_edge = n_drop = 0
        for c in range(1, n_):
            if st_[c, cv2.CC_STAT_AREA] < MINA: continue
            cm = lab_ == c
            if (cm & SqM).any(): keep |= cm & SqM; keep_sq |= cm & SqM; n_sq += 1          # 2f 方框：只改方框區裡
            elif float(np.mean(ed[cm] < EDGE)) < EFRAC: keep |= cm & (ed >= 3); n_in += 1   # 熱點裡的暗條／暗點（跳色 4 那種）；貼邊 3 px 內不動
            else: n_edge += 1                                          # 板邊暗線：不動
        def build(kp):
            filled = fill_holes(cv2.morphologyEx(kp.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0) | kp
            Sq = (cv2.dilate(filled.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & inb
            inp = cv2.inpaint(base, Sq.astype(np.uint8), 5, cv2.INPAINT_TELEA).astype(np.float32)
            shape = filled & ~(cv2.erode(filled.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
            ring = cv2.GaussianBlur(shape.astype(np.float32), (0, 0), 0.7); ring = ring/ring.max() if ring.max() > 0 else ring
            return Sq, inp, inp - DOFV[np.clip(np.round(inp), 0, 255).astype(np.int64)]*ring
        if keep.any():
            Sq, inp, tgt = build(keep); n2_, lab2_ = cv2.connectedComponents(Sq.astype(np.uint8), 8); drop = np.zeros_like(keep)
            for c2 in range(1, n2_):
                cm2 = lab2_ == c2
                if (cm2 & keep_sq).any(): continue
                if float((inp - tgt)[cm2].max()) >= float((inp - y.astype(np.float32))[cm2].max()) - TOL: drop |= cm2   # 修後不會變淡 → 維持 h7
            if drop.any():
                n_drop = int(cv2.connectedComponents(drop.astype(np.uint8), 8)[0] - 1); keep = keep & ~drop
                if keep.any(): Sq, inp, tgt = build(keep)
        if keep.any():
            new_y = np.where(Sq, np.clip(np.round(tgt), 0, 255), y).astype(np.uint8); ch = Sq & (new_y != y)
            if ch.any():
                inv = np.searchsorted(tab, new_y[ch].astype(np.int64), side='left').clip(9, 255).astype(np.uint8)
                xl2 = xl.copy(); xl2[ch] = inv; assert (xl2[~Sq] == xl[~Sq]).all(); assert cv2.imwrite(str(d_), xl2)
                if not gan_ok:
                    surv_out[nm]['pass'] = True; surv_out[nm]['frame_fix_only'] = True
                    surv_out[nm]['note'] = 'GAN output rejected by h7 survival (corr<0.6); refined replaced by the 2f input with the frame fix only; pass=True only so the frame fix is pasted'; failed_fixed.append(int(r['row']))
                mod.append({'row': int(r['row']), 'gan_used': gan_ok, 'marks_px': int(keep.sum()), 'region_px': int(Sq.sum()), 'px_changed': int(ch.sum()), 'comp_square': n_sq, 'comp_inside': n_in, 'comp_edge_skipped': n_edge, 'inside_dropped_not_lighter': n_drop, 'min_edge_dist_changed': float(ed[ch].min())})
                continue
    shutil.copyfile(s_, d_); same += 1
shutil.copyfile(src/'refined/transforms.json', dst/'refined/transforms.json'); shutil.copyfile(src/'refined/transforms.json', dst/'transforms.json'); (dst/'survival_hot.json').write_text(json.dumps(surv_out), encoding='utf-8')
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest(); modn = {f'{m["row"]:05d}.png' for m in mod}
bad = [p.name for p in (src/'refined').glob('*.png') if p.name not in modn and sha(p) != sha(dst/'refined'/p.name)]; assert not bad, bad[:5]
rec = {'rule': f'h7 dark-mark fade v-e (inside marks that would not get lighter by more than {TOL} gray are left as h7; h7-rejected hot rows: same fix on the 2f input, refined replaced, pass flag set; edge distance counts the image border as board edge; components with >= {EFRAC} of pixels within {EDGE} px of the board edge are left untouched unless they touch a 2f square region, where only the in-square part changes): near-hotspot (|layer|>2 dilated 4 px, >=3 px from board edge) black-hat(9x9) > {BH_T} components >= {MINA} px; inpaint; re-add outer 3-px band of each mark at palette colour difference {TDE}; inverse curve; other bytes identical',
       'src': 'hot_gan_colour/h7_smoke', 'rows_modified': len(mod), 'files_identical': same, 'modified': mod}
byrow = {m['row']: m for m in mod}
for rw_ in (2470, 760, 1832, 86, 358, 1218, 1474, 1502, 1814, 2146, 1778, 2382):
    m_ = byrow.get(rw_); print('row', rw_, {k: m_[k] for k in ('comp_square', 'comp_inside', 'comp_edge_skipped', 'min_edge_dist_changed', 'px_changed')} if m_ else 'unchanged (identical to h7)', flush=True)
rec['failed_rows_given_frame_fix_only'] = failed_fixed
met = json.loads((src/'metrics.json').read_bytes())
met['post_fix'] = {'src': 'hot_gan_colour/h7_smoke', 'rule': rec['rule'], 'rows_modified': len(mod), 'failed_rows_given_frame_fix_only': failed_fixed,
                   'gate_note': 'gate and pass rates are the h7 GAN own survival (computed on GAN outputs before this post-hoc fix); every other metric field above is also from h7_smoke, before the fix'}
(dst/'metrics.json').write_text(json.dumps(met, indent=1), encoding='utf-8')
cal = json.loads((R/'cache/tmp/h7_calib_tiles.json').read_bytes()); shown = {int(v) for v in cal['tiles'].values()} | {int(v) for v in cal['jump_rows'][:12]}
print('failed rows fixed (frame fix only)', failed_fixed, '| any of them in the preview sheets', sorted(set(failed_fixed) & shown), '| gate inherited', met.get('gate'), flush=True)
(dst/'fix_receipt.json').write_text(json.dumps(rec, indent=1), encoding='utf-8'); (dst/'DONE').write_text('DONE h7 dark-mark fade\n', encoding='ascii')
print('rows modified', len(mod), '| files identical', same, '| marks px median', float(np.median([m['marks_px'] for m in mod])) if mod else 0,
      '| components square/inside/edge-skipped', sum(m['comp_square'] for m in mod), sum(m['comp_inside'] for m in mod), sum(m['comp_edge_skipped'] for m in mod),
      '| inside regions left as h7 (not lighter)', sum(m['inside_dropped_not_lighter'] for m in mod), flush=True)
