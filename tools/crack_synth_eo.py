"""可見光（EO）合成裂縫（12/03 晚：裂縫也用合成圖擴充，先畫假裂縫、再給 GAN 修）。

照訓練集三種官方裂縫的長相畫在正常板子上（同一張影格另取一片沒畫的正常板當負例）：
- spot（G01 白斑型）：亮板上 1～5 個小白點（半徑約板短邊 2～5%，略模糊）。
- arc（G07 暗弧型）：圓心在板外、圓弧切進板子的一大片暗區（占板面 15～45%，亮度乘 0.55～0.8，邊緣柔和，偶有較深的弧邊）。
- break（G04 破裂型）：從板邊附近一點放射出 3～8 條細碎裂線＋零星暗點。
只用 G01、G07 以外航次的影格（留出 G01＋G07 當裂縫的跨型檢驗）；固定種子；全自動、不看任何測試標註。
輸出（第三版，12/03 晚）：畫法與第二版相同（同種子、同順序，畫出來一模一樣），改存**不帶綠框的模組小塊**（依模組四角拉正成 112×192，
長邊直放）供 GAN 精修：每對存「畫了的那片 P」「同一片沒畫的版本 U（量精修後畫痕存活用）」「對照那片 N」「畫痕遮罩 M」，PNG 無損；
manifest.json 記每列的來源影格、四角座標與小塊路徑。compose_pair() 把（精修或未精修的）小塊依原四角貼回原圖，再由呼叫端裁 VLM 切片；
訓練與預覽共用這個函式。另出一張「訓練集真裂縫／合成裂縫（未精修）」兩區預覽。
  <ROOT>/envs/py311/python.exe -I -B -u -X utf8 crack_synth_eo.py --pairs 1200
"""
import argparse
import json
import math
import pathlib
import random
import sys

ROOT = pathlib.Path(sys.executable).resolve().parents[2]
TRAIN = ROOT/'data/train/9_16_train_set/train'
OUT = ROOT/'runs/synth_keep/aicup_synth/crack_eo_v4'
HELD = ('G01', 'G07')
PW, PH = 112, 192   # 模組小塊：短邊×長邊（測試集可見光模組中位約 87×144，前 9 成在 147×248 以內）


def rect_transform(q, np, cv2):
    """四角 → (順時針排好、短邊在前的四角, 正向矩陣, 反向矩陣)。依角度排序（影像座標 y 向下＝順時針），不會鏡像。"""
    q = np.asarray(q, np.float32); c = q.mean(0)
    o = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    if np.linalg.norm(o[1] - o[0]) > np.linalg.norm(o[2] - o[1]): o = np.roll(o, -1, axis=0)
    dst = np.array([[0, 0], [PW - 1, 0], [PW - 1, PH - 1], [0, PH - 1]], np.float32)
    return o, cv2.getPerspectiveTransform(o, dst), cv2.getPerspectiveTransform(dst, o)


def rectify(img, q, np, cv2, interp=None):
    _, m, _ = rect_transform(q, np, cv2)
    return cv2.warpPerspective(img, m, (PW, PH), flags=cv2.INTER_LINEAR if interp is None else interp, borderMode=cv2.BORDER_REPLICATE)


def add_delta(img, delta, q, np, cv2):
    """把小塊座標下的改動量（int16，精修後−精修前）依四角轉回 img 並疊上（就地修改並回傳）；
    只在板子外接框內計算，板內邊緣內縮 1 px（板框線維持原圖）。改動量本身經一次重取樣，原圖不重取樣。"""
    o, _, inv = rect_transform(q, np, cv2)
    x0, y0 = np.floor(o.min(0)).astype(int) - 2; x1, y1 = np.ceil(o.max(0)).astype(int) + 3
    x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(img.shape[1], x1), min(img.shape[0], y1)
    t = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64) @ inv
    win = cv2.warpPerspective(delta.astype(np.float32), t, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8); cv2.fillPoly(m, [np.round(o - [x0, y0]).astype(np.int32)], 1)
    m = cv2.erode(m, np.ones((3, 3), np.uint8)).astype(bool)
    sub = img[y0:y1, x0:x1].astype(np.float32); sub[m] += win[m]
    img[y0:y1, x0:x1] = np.clip(np.round(sub), 0, 255).astype(np.uint8)
    return img


def compose_pair(img, rows, window_of, delta_of, np, cv2):
    """同一對（同一張影格）的正負兩列 → 合成影格（原圖複本）：
    先把正例那片「畫好的原解析度區域」原樣貼回（window_of(row) 給 BGR uint8），
    再對每列疊上 GAN 的改動量（delta_of(row) 給 int16 小塊；None＝未精修，不疊）。"""
    out = img.copy()
    for r in rows:
        if r['label'] == 'crack':
            x0, y0, x1, y1 = r['window']; out[y0:y1, x0:x1] = window_of(r)
    if delta_of is not None:
        for r in rows: add_delta(out, delta_of(r), r['quad'], np, cv2)
    return out


def need(ok, msg):
    if not ok: raise SystemExit(msg)


def quad_of(o, np, cv2):
    p = np.asarray(o['points'], np.float32)
    if len(p) == 2: p = np.array([[p[0][0], p[0][1]], [p[1][0], p[0][1]], [p[1][0], p[1][1]], [p[0][0], p[1][1]]], np.float32)
    return cv2.boxPoints(cv2.minAreaRect(p)).astype(np.float32) if len(p) != 4 else p


def module_mask(shape, q, np, cv2):
    m = np.zeros(shape[:2], np.float32); cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1.0); return m


def paint(img, q, kind, rng, np, cv2, style='v2', avoid=None):
    """在 img（BGR uint8）的板子 q 內畫一種裂縫；只在板子周圍的小窗內計算。回傳（新圖, 畫痕遮罩 uint8 0/255，不含雜訊）。
    style='v3' 的暗弧是會延伸到鄰板的投影陰影：小窗外擴到長邊 0.7 倍；avoid（另一片板子的四角，例如同對的 N）那片不畫。"""
    margin = 8
    if kind == 'arc' and style in ('v3', 'v4', 'v5'):
        margin = int(max(np.linalg.norm(q[(i+1) % 4] - q[i]) for i in range(4))*(1.0 if style == 'v5' else 0.7)) + 8
    x0, y0 = np.floor(q.min(0)).astype(int) - margin; x1, y1 = np.ceil(q.max(0)).astype(int) + margin
    x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(img.shape[1], x1), min(img.shape[0], y1)
    out = img.copy(); mask = np.zeros(img.shape[:2], np.uint8)
    av = module_mask((y1 - y0, x1 - x0), np.asarray(avoid, np.float32) - np.array([x0, y0], np.float32), np, cv2) if avoid is not None else None
    win, sig = paint_window(img[y0:y1, x0:x1], q - np.array([x0, y0], np.float32), kind, rng, np, cv2, style, av)
    out[y0:y1, x0:x1] = win; mask[y0:y1, x0:x1] = (sig > .03).astype(np.uint8) * 255
    return out, mask, (int(x0), int(y0), int(x1), int(y1))


def paint_window(img, q, kind, rng, np, cv2, style='v2', avoid=None):
    H, W = img.shape[:2]; m = module_mask(img.shape, q, np, cv2); f = img.astype(np.float32)
    c0 = q.mean(0); e = [np.linalg.norm(q[(i+1) % 4] - q[i]) for i in range(4)]; short = max(4., min(e)); long_ = max(e)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if kind == 'arc' and style == 'v5':
        # v5（12/04 v4 目視：明顯改善，但圓形、橢圓都要有）：同 v4（陰影跨過板縫、柔和半影、不避開 N），形狀一半圓、一半橢圓
        # （長短軸比 1.3～2.2、方向隨機、面積和同半徑的圓相近）；圓心沿內法線的位移以「該方向的半徑」為準，確保跨過板縫。
        side = rng.randrange(4); a_, b_ = q[side], q[(side+1) % 4]; pe = a_ + (b_ - a_)*rng.uniform(.15, .85)
        inward = c0 - pe; inward = inward/(np.linalg.norm(inward) + 1e-6)
        R = short*rng.uniform(.3, .6); asp = 1.0 if rng.random() < .5 else rng.uniform(1.3, 2.2); th = rng.uniform(0, math.pi)
        Ra, Rb = R*math.sqrt(asp), R/math.sqrt(asp); ca, sa = math.cos(th), math.sin(th)
        phi = math.atan2(inward[1], inward[0]) - th; ext = math.sqrt((Ra*math.cos(phi))**2 + (Rb*math.sin(phi))**2)
        cen = pe + inward*ext*rng.uniform(-.35, .25); w = max(1., R*rng.uniform(.12, .3))
        u_ = (xx - cen[0])*ca + (yy - cen[1])*sa; v_ = -(xx - cen[0])*sa + (yy - cen[1])*ca
        dn = np.sqrt((u_/Ra)**2 + (v_/Rb)**2)*R; s_ = np.clip((R + w - dn)/(2*w), 0, 1); shade = s_*s_*(3 - 2*s_)
        dark = rng.uniform(.55, .78); tint = np.array([1.0, .97, .93], np.float32)
        f = f*(1 - shade[..., None]*(1 - dark*tint)); sig = shade*m
    elif kind == 'arc' and style in ('v3', 'v4'):
        # v4（12/04 第三版目視：真實的弧不會被切斷，旁邊那片會接著有另一個弧）：不再避開同對的 N（真實 G07 旁邊那片有另一段弧、也沒被標成裂縫），
        # 圓心離邊的位移改成 −0.35R～+0.25R，陰影一定跨過那條板縫、在旁邊那片接著出現弧；亂數取用順序與 v3 相同。
        # 第三版（12/04：基本弧形畫得不像、邊緣缺少暈邊）照訓練集 G07 真實暗弧（8 個視角、看起來是同一片板子的同一塊陰影）：
        # 圓形陰影、圓心在板內靠某一邊（可略出板），半徑約短邊 0.3～0.6；邊緣柔和漸層（半影寬約半徑 12～30%，smoothstep）；
        # 深度乘 0.55～0.78、略偏藍灰；格線靠乘法保留；陰影是投影，不受板框限制、可延伸到鄰板（avoid 那片除外）；畫痕遮罩只取板內。
        side = rng.randrange(4); a_, b_ = q[side], q[(side+1) % 4]; pe = a_ + (b_ - a_)*rng.uniform(.15, .85)
        inward = c0 - pe; inward = inward/(np.linalg.norm(inward) + 1e-6)
        R = short*rng.uniform(.3, .6); cen = pe + inward*R*(rng.uniform(-.3, .45) if style == 'v3' else rng.uniform(-.35, .25)); w = max(1., R*rng.uniform(.12, .3))
        d = np.sqrt((xx - cen[0])**2 + (yy - cen[1])**2); s_ = np.clip((R + w - d)/(2*w), 0, 1); shade = s_*s_*(3 - 2*s_)
        if avoid is not None and style == 'v3': shade = shade*(1 - avoid*(1 - m))   # 只避開 N 和 P 不重疊的部分（標註有重疊的框時，P 自己不能被遮掉）
        dark = rng.uniform(.55, .78); tint = np.array([1.0, .97, .93], np.float32)
        f = f*(1 - shade[..., None]*(1 - dark*tint)); sig = shade*m
    elif kind == 'break' and style in ('v3', 'v4', 'v5'):
        # 第三版：G04 真實樣子是板邊附近一小團偏褐色的細斑點（不是黑點），幾乎沒有裂線
        lay = np.zeros((H, W), np.float32); side = rng.randrange(4); t = rng.uniform(.15, .85)
        o = q[side] + t*(q[(side+1) % 4]-q[side]); o = o + (c0-o)*rng.uniform(.03, .12)
        for _ in range(rng.randint(6, 22)):
            a_ = rng.uniform(0, 2*math.pi); p = o + rng.uniform(0, short*.22)*np.array([math.cos(a_), math.sin(a_)], np.float32)
            cv2.circle(lay, (int(round(p[0])), int(round(p[1]))), rng.choice([0, 1, 1]), 1.0, -1, cv2.LINE_AA)
        lay = cv2.GaussianBlur(lay, (0, 0), .45) * m * rng.uniform(.5, .85)
        col = np.array([35., 75., 120.], np.float32)*rng.uniform(.8, 1.2)   # BGR 偏褐
        f = f*(1 - lay[..., None]) + col*lay[..., None]; sig = lay
    elif kind == 'spot':  # 第二版：白點更小、更亮、邊緣較銳（G01 實例是 2～4 個清楚的小白點）
        lay = np.zeros((H, W), np.float32)
        for _ in range(rng.choice([1, 2, 2, 3, 3, 4])):
            u, v = rng.uniform(.12, .88), rng.uniform(.12, .88)
            p = q[0] + u*(q[1]-q[0]) + v*(q[3]-q[0]); r = max(.8, short*rng.uniform(.012, .028))
            lay = np.maximum(lay, np.exp(-(((xx-p[0])**2 + (yy-p[1])**2) / (2*(r*rng.uniform(.8, 1.2))**2))))
        lay = cv2.GaussianBlur(np.clip(lay*1.6, 0, 1), (0, 0), rng.uniform(.3, .6)) * m * rng.uniform(.75, 1.)
        f = f + (255. - f) * lay[..., None]; sig = lay
    elif kind == 'arc':  # 第二版：一大片圓形暗區（蓋住板面 25～55%），邊界較清楚、略偏藍灰
        side = rng.randrange(4); a, b = q[side], q[(side+1) % 4]; mid = a + (b-a)*rng.uniform(.25, .75); out = mid - c0; out = out/(np.linalg.norm(out)+1e-6)
        R = long_*rng.uniform(.55, 1.0); cen = mid + out*R*rng.uniform(.15, .55)
        d = np.sqrt((xx-cen[0])**2 + (yy-cen[1])**2); inside = np.clip((R - d)/max(1., short*.02), 0, 1)
        inside = cv2.GaussianBlur(inside, (0, 0), rng.uniform(.5, 1.4)) * m
        dark = rng.uniform(.42, .68); tint = np.array([1.0, .97, .93], np.float32)   # BGR：暗區略偏藍
        f = f * (1 - inside[..., None]*(1 - dark*tint)); sig = inside
    else:  # break，第二版：板邊附近一小群細小暗點，加 0～3 條很淡的短裂線（G04 實例幾乎只看得到暗點）
        lay = np.zeros((H, W), np.float32); side = rng.randrange(4); t = rng.uniform(.15, .85)
        o = q[side] + t*(q[(side+1) % 4]-q[side]); o = o + (c0-o)*rng.uniform(.03, .15)
        for _ in range(rng.randint(5, 20)):
            a_ = rng.uniform(0, 2*math.pi); p = o + rng.uniform(0, short*.3)*np.array([math.cos(a_), math.sin(a_)], np.float32)
            cv2.circle(lay, (int(round(p[0])), int(round(p[1]))), rng.choice([0, 1, 1]), 1.0, -1, cv2.LINE_AA)
        for _ in range(rng.randint(0, 3)):
            ang = rng.uniform(0, 2*math.pi); pts = [o.copy()]; seg = max(1.5, short*rng.uniform(.03, .07))
            for _ in range(rng.randint(3, 6)):
                ang += rng.uniform(-.7, .7); pts.append(pts[-1] + seg*np.array([math.cos(ang), math.sin(ang)], np.float32))
            cv2.polylines(lay, [np.round(np.array(pts)).astype(np.int32)], False, .45, 1, cv2.LINE_AA)
        lay = cv2.GaussianBlur(lay, (0, 0), .4) * m * rng.uniform(.3, .6)
        f = f * (1 - lay[..., None]); sig = lay
    noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(1., 2.5), f.shape).astype(np.float32) * m[..., None]
    return np.clip(f + noise, 0, 255).astype(np.uint8), sig


def main():
    global OUT
    ap = argparse.ArgumentParser(); ap.add_argument('--pairs', type=int, default=1200)
    ap.add_argument('--style', default='v2', choices=('v2', 'v3', 'v4', 'v5'), help='v5：v4＋暗弧一半圓一半橢圓；v4：暗弧陰影一定跨過板縫延伸到旁邊那片、不避開 N；v3：暗弧照 G07 真實樣子（圓形投影陰影、柔和半影、可延伸到鄰板）、裂紋偏褐色細斑點（12/04）')
    ap.add_argument('--out', default='', help='輸出資料夾名（runs/synth_keep/aicup_synth/ 底下）；預設 crack_eo_v4'); a = ap.parse_args()
    if a.out: OUT = ROOT/'runs/synth_keep/aicup_synth'/a.out
    need(not OUT.exists(), 'output exists; never overwrite')
    sys.path.insert(0, str(ROOT/'code_releases/vlmhn-5bd76ec/src')); sys.path.insert(0, str(ROOT/'envs/vlm_adapter_libs_0171'))
    import cv2
    import numpy as np
    from spkit.data.labelme import load_train_gt
    from spkit.data.splits import load_groups
    here = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(here))
    from vlm_train_ir_aug import crop
    gt = load_train_gt(str(TRAIN), modalities=('EO',))
    groups = load_groups(str(ROOT/'data/supplement/SolarDefectDataset_supplement/train_groups.csv'))
    frames = [k for k in sorted(gt) if groups.get(pathlib.Path(k).stem) not in HELD and groups.get(pathlib.Path(k).stem)
              and sum(o['label'] == 'solar_panel' for o in gt[k]) >= 2 and not any(o['label'] == 'crack' for o in gt[k])]
    rng = random.Random(20261203); rng.shuffle(frames); rows = []; (OUT/'patches').mkdir(parents=True)
    kinds = ['spot', 'arc', 'break']; fi = 0; trip = []
    while len(rows) < 2*a.pairs:
        k = frames[fi % len(frames)]; fi += 1
        normals = [j for j, o in enumerate(gt[k]) if o['label'] == 'solar_panel' and len(o['points']) >= 2]
        jp, jn = rng.sample(normals, 2); kind = kinds[(len(rows)//2) % 3]
        img = cv2.imread(str(TRAIN/'EO/image'/pathlib.Path(k).name), cv2.IMREAD_COLOR); need(img is not None, 'unreadable '+k)
        qp, qn = quad_of(gt[k][jp], np, cv2), quad_of(gt[k][jn], np, cv2)
        syn, pmask, win = paint(img, qp, kind, rng, np, cv2, a.style, qn if a.style == 'v3' else None)
        pair = len(rows)//2; stem = f'patches/{pair:05d}'
        P, U, N = rectify(syn, qp, np, cv2), rectify(img, qp, np, cv2), rectify(syn, qn, np, cv2)
        M = rectify(pmask, qp, np, cv2, cv2.INTER_NEAREST)
        if a.style in ('v3', 'v4', 'v5') and not M.any(): continue   # 第三版：畫痕拉正後消失（極少數）就換下一張影格，不中斷
        need(M.any(), f'paint mask vanished after rectifying pair {pair}')
        x0, y0, x1, y1 = win
        for nm, arr in (('P', P), ('U', U), ('N', N), ('M', M), ('W', syn[y0:y1, x0:x1])):
            need(cv2.imwrite(str(OUT/f'{stem}_{nm}.png'), arr), 'png write failed')
        base = dict(pair=pair, source=k, flight=groups[pathlib.Path(k).stem], kind=kind)
        rp = dict(base, row=len(rows), obj=jp, quad=qp.tolist(), label='crack', patch=f'{stem}_P.png', twin=f'{stem}_U.png', mask=f'{stem}_M.png',
                  window=list(win), window_png=f'{stem}_W.png')
        rows.append(rp); rows.append(dict(base, row=len(rows), obj=jn, quad=qn.tolist(), label='solar_panel', patch=f'{stem}_N.png'))
        if pair < 30:  # 自查：未精修時貼回的合成影格必須和直接畫的逐像素相同；零改動量也不能改變任何像素
            wpng = cv2.imread(str(OUT/f'{stem}_W.png'), cv2.IMREAD_COLOR)
            back = compose_pair(img, rows[-2:], lambda r: wpng, None, np, cv2)
            back0 = compose_pair(img, rows[-2:], lambda r: wpng, lambda r: np.zeros((PH, PW, 3), np.int16), np, cv2)
            trip.append(int(np.abs(back.astype(np.int16) - syn.astype(np.int16)).max()) + int(np.abs(back0.astype(np.int16) - syn.astype(np.int16)).max()))
    need(max(trip) == 0, f'compose does not reproduce the painted frame exactly (max diff {max(trip)})')
    (OUT/'manifest.json').write_text(json.dumps(dict(rows=rows, held_flights=list(HELD), seed=20261203, patch_wh=[PW, PH], style=a.style), ensure_ascii=False), encoding='utf-8')
    print('compose self-check: unrefined and zero-delta composites identical to painted frames (30 pairs)', flush=True)
    # 預覽：上＝訓練集官方裂縫（含留出航次，只供目視），下＝合成裂縫（三型各兩張）
    real = [(kk, j) for kk, v in sorted(gt.items()) for j, o in enumerate(v) if o['label'] == 'crack' and len(o['points']) >= 2]
    rr = random.Random(7); byg = {}
    for kk, j in real: byg.setdefault(groups.get(pathlib.Path(kk).stem), []).append((kk, j))
    top = []
    for g in ('G01', 'G04', 'G07'):
        for kk, j in rr.sample(byg[g], 2):
            im = cv2.imread(str(TRAIN/'EO/image'/pathlib.Path(kk).name), cv2.IMREAD_COLOR); x = cv2.resize(crop(im, quad_of(gt[kk][j], np, cv2)), (224, 224))
            cv2.putText(x, f'REAL {g}', (4, 18), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2); top.append(x)
    bot = []
    for kind in ('spot', 'break', 'arc'):
        for r0 in [r for r in rows if r['kind'] == kind and r['label'] == 'crack'][:2]:
            im = cv2.imread(str(TRAIN/'EO/image'/pathlib.Path(r0['source']).name), cv2.IMREAD_COLOR)
            pr = [r for r in rows if r['pair'] == r0['pair']]
            comp = compose_pair(im, pr, lambda r: cv2.imread(str(OUT/r['window_png']), cv2.IMREAD_COLOR), None, np, cv2)
            x = cv2.resize(crop(comp, np.asarray(r0['quad'], np.float32)), (224, 224))
            cv2.putText(x, f'SYNTH {kind}', (4, 18), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2); bot.append(x)
    cv2.imwrite(str(OUT/'preview_real_vs_synth.png'), np.vstack([np.hstack(top), np.hstack(bot)]))
    (OUT/'DONE').write_text('DONE exit=0\n', encoding='ascii')
    print('saved', len(rows), 'rows', a.pairs, 'pairs from', len({r['source'] for r in rows}), 'frames; flights', sorted({r['flight'] for r in rows}), flush=True)


if __name__ == '__main__': main()
