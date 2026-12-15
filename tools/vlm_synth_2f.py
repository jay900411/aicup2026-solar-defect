"""VLM 用的合成熱點（12/03 晚：合成資料也給 VLM 訓練）。

原樣重做 2f 合成（synth_2f_remote.py，種子 20261202；段 0 式成像後的灰階整張圖上畫框住型／影子型熱點，同影格配一片變亮但沒熱點的負例），
先驗證重做的板子切片和 merged2f_s61 的 2f 列逐位元相同，再用 g1 精修器修板子那一塊（同經目視核可的 merged2f_s61ganall），
並和該資料集的精修結果比對；最後把修好的板子貼回整張圖，存成無損 PNG（每對一張圖）與清單。
訓練時再依清單的框切 VLM 的大範圍切片（灰階版直接切；偽彩色版先用 Ironbow 色盤上色再切）。CPU 執行，不用 GPU、不讀測試資料。
  <ROOT>/envs/py311/python.exe -I -B -u -X utf8 vlm_synth_2f.py   （和 synth_2f_remote.py 放同一目錄）
"""
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path(sys.executable).resolve().parents[2]
A = ROOT/'runs'/'synth_keep'/'aicup_synth'
OUT = A/'vlm2f_g1'
REL = ROOT/'code_releases'/'hardneg-fb291de'
NP = 3000


def need(ok, msg):
    if not ok: raise SystemExit(msg)


def main():
    need(not OUT.exists(), 'output exists; never overwrite')
    path = HERE/'v33a_chain'/'synth_2f_remote.py'
    src = (path if path.is_file() else HERE/'synth_2f_remote.py').read_text(encoding='utf-8')
    ns = {'__name__': 'synth2f_prefix'}
    exec(compile(src[:src.index('import tempfile, time')], 'synth_2f_remote.py', 'exec'), ns)   # 函式、參數、標註、色盤；不跑主迴圈
    np, cv2, random, stem = ns['np'], ns['cv2'], ns['random'], ns['stem']
    gt, groups, frames, lut, tr = ns['gt'], ns['groups'], ns['frames'], ns['lut'], ns['tr']
    import csv
    import torch
    torch.set_num_threads(4)
    t0 = time.time()
    # ① 原樣重做主迴圈（亂數消耗順序與原程式相同；emit 與 PREV 不消耗亂數）
    rng = random.Random(20261202); rows = []; pairs = []
    i = 0; fi = 0; order2 = frames[:]; rng.shuffle(order2); npair = 0
    while i < NP:
        k = order2[fi % len(order2)]; fi += 1
        objs = gt[k]; cand = ns['cands'](objs, 2)
        if cand is None: continue
        kind = 'V1' if npair % 2 == 0 else 'V2'
        jp, jn = rng.sample(cand, 2); quads = [ns['box'](o) for o in objs]
        mode = rng.choices(['whole', 'mid', 'none'], [0.5, 0.3, 0.2])[0]
        g0 = cv2.imread(str(tr/'IR'/'image'/pathlib.Path(k).name), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        lvl = min(250.0, float(np.percentile(g0, 99.5)) + rng.uniform(2, 12))
        for j in (jp, jn):
            g0 = ns['brighten'](g0, quads[j], mode, lvl, random.Random(rng.randrange(1 << 30)))
        sh = ns['shapes'](rng, kind); amp = {kk: rng.uniform(*v) for kk, v in ns['P'][kind].items()}
        Gb = g0.copy(); H, W = Gb.shape; s = ns['frame_scale'](quads, 61.0)
        G1 = cv2.resize(Gb.astype(np.uint8), (max(1, int(round(W*s))), max(1, int(round(H*s)))), interpolation=cv2.INTER_AREA) if s < 1.0 else Gb.astype(np.uint8)
        sx, sy = G1.shape[1]/W, G1.shape[0]/H
        q1p, q1n = quads[jp]*np.array([sx, sy], np.float32), quads[jn]*np.array([sx, sy], np.float32)
        lay = ns['warp_layer'](ns['layer_for'](sh, kind, amp, True), q1p, G1.shape) + ns['warp_layer'](ns['layer_for'](sh, kind, amp, False), q1n, G1.shape)
        base = lut.to_gray(ns['render_he_pseudocolor'](G1, lut.palette, 95, 4)).astype(np.float32)
        g61 = ns['texture'](base, lay, rng)
        pairs.append(dict(frame=g61, source=k, flight=groups[stem(k)], kind=kind))
        for q, j, pk in ((q1p, jp, 'pos'), (q1n, jn, 'neg')):
            rows.append(dict(row=i, pair=npair, key=f'synth/{stem(k)}/{j}/{pk}_{kind}', quad=q, label='hotspot' if pk == 'pos' else 'solar_panel'))
            i += 1
        npair += 1
    print('regenerated', len(rows), 'rows', len(pairs), 'pairs', round(time.time()-t0), 's', flush=True)
    # ② 和 merged2f_s61 的 2f 列逐位元比對（最後 NP 列，依產生順序）
    def load(name):
        d = A/name; arr = np.load(d/'crops_IR.npy', mmap_mode='r')
        man = list(csv.DictReader(open(d/'manifest_IR.csv', encoding='utf-8'))); need(len(man) == len(arr), name+' manifest/crops differ')
        return arr, man
    sim, man = load('merged2f_s61'); gan, man2 = load('merged2f_s61ganall'); n0 = len(sim) - NP
    need(len(gan) == len(sim) and [m['key'] for m in man[n0:]] == [r['key'] for r in rows] and [m['key'] for m in man2[n0:]] == [r['key'] for r in rows],
         'regenerated keys differ from the 2f rows of merged2f_s61 / ganall')
    warp = ns['warp_module']; ch0 = []
    for r in rows:
        x = warp(pairs[r['pair']]['frame'], r['quad'], 80, 128); ch0.append(x)
        need(np.array_equal(x, sim[n0 + r['row'], 0]), f'regenerated module crop differs at row {r["row"]}')
    print('determinism ok: all', len(rows), 'module crops identical to merged2f_s61', flush=True)
    # ③ g1 精修器（CPU），和 ganall 比對
    gsrc = (REL/'gan_refine_2f.py').read_text(encoding='utf-8'); gns = {}
    exec('import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n' + gsrc[gsrc.index('class ResBlock'):gsrc.index('def d_net')], gns)
    m = json.loads((A/'gan2f'/'g1'/'metrics.json').read_text(encoding='utf-8'))['cfg']
    if 'ngf' not in m:
        m = dict(m, **{kk: v for kk, v in json.loads((A/'gan2f'/m['init']/'metrics.json').read_text(encoding='utf-8'))['cfg'].items() if kk in ('ngf', 'nb')})
    need(not m.get('two_g'), 'g1 is expected to be a single generator')
    G = gns['Gen'](m['ngf'], m['nb']); G.load_state_dict(torch.load(A/'gan2f'/'g1'/'G_ema.pt', map_location='cpu')); G.eval()
    refined = []; diffs = []
    with torch.no_grad():
        for b in range(0, len(ch0), 64):
            x8 = torch.from_numpy(np.ascontiguousarray(np.stack(ch0[b:b+64])))
            x = (x8.float()/127.5 - 1.0).unsqueeze(1); y = G(x); y = torch.where((x8 <= 8).unsqueeze(1), x, y)
            y8 = ((y.squeeze(1) + 1)*127.5).round().clamp(0, 255).to(torch.uint8).numpy()
            for t, yy in enumerate(y8):
                refined.append(yy); diffs.append(float(np.abs(yy.astype(np.int16) - gan[n0 + b + t, 0].astype(np.int16)).mean()))
    print('refiner vs ganall: mean abs diff per crop median', round(float(np.median(diffs)), 3), 'max', round(max(diffs), 3), flush=True)
    need(max(diffs) < 2.0, 'CPU refinement differs from the approved refined set')
    # ④ 貼回整張圖，存無損 PNG 與清單
    OUT.mkdir(parents=True); (OUT/'frames').mkdir()
    dst = np.float32([[0, 0], [80, 0], [80, 128], [0, 128]]); comp = [p['frame'].copy() for p in pairs]
    for r, y8 in zip(rows, refined):
        f = comp[r['pair']]; Hh, Ww = f.shape
        Minv = cv2.getPerspectiveTransform(dst, r['quad'].astype(np.float32))
        back = cv2.warpPerspective(y8, Minv, (Ww, Hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        cover = cv2.erode(cv2.warpPerspective(np.full((128, 80), 255, np.uint8), Minv, (Ww, Hh), flags=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8))
        f[cover > 0] = back[cover > 0]
    for p, f in enumerate(comp):
        need(cv2.imwrite(str(OUT/'frames'/f'{p:04d}.png'), f), 'png write failed')
    man_out = [dict(row=r['row'], pair=r['pair'], key=r['key'], frame=f'frames/{r["pair"]:04d}.png', source=pairs[r['pair']]['source'],
                    flight=pairs[r['pair']]['flight'], kind=pairs[r['pair']]['kind'], label=r['label'], quad=r['quad'].round(3).tolist()) for r in rows]
    (OUT/'manifest.json').write_text(json.dumps(dict(rows=man_out, source='synth_2f_remote.py seed 20261202 + g1 refiner (as merged2f_s61ganall)',
                                                     refiner_mean_abs_diff_median=float(np.median(diffs)), flights=sorted({p['flight'] for p in pairs})), ensure_ascii=False), encoding='utf-8')
    (OUT/'DONE').write_text('DONE exit=0\n', encoding='ascii')
    print('saved', len(comp), 'frames', len(man_out), 'rows to', OUT, round(time.time()-t0), 's', flush=True)


if __name__ == '__main__': main()
