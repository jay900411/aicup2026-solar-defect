"""2f 合成熱點畫在哪（12/04 熱點 h3 試跑：板子壓回橘紫色了，但熱點一起不見；保護條件只看整片相關，熱點小就被抹掉，而 2f 清單沒存熱點位置）。
原樣重做 vlm_synth_2f.py 的主迴圈 ①（固定種子 20261202、亂數消耗順序相同；12/03 已逐位元驗過可重現），每一對多存：
- 正例的熱點圖層＝layer_for(pos=True) − layer_for(pos=False)：扣掉正負兩邊共有的格線／條帶，只留方塊、尖點、光暈等熱點成分；
  用原程式的 warp_layer 轉到影格座標，再用 hot_gan_colour_v2.rect_gray 拉正成 80×128（和 GAN 訓練的模組小塊同一套座標）。負例存 0。
驗證：重做的鍵與四角和 vlm2f_g1 清單逐列相同（四角差 <2e-3）；前 20 對影格在兩片模組以外（四角各外擴 5 px）的像素和 vlm2f_g1 影格相同。
輸出（不覆寫）：runs/synth_keep/aicup_synth/vlm2f_g1_masks/{layers.npz（hot：[N,128,80] float16，依 vlm2f_g1 清單列順序）, summary.json, DONE}。
CPU 執行、不讀測試資料：  <ROOT>/envs/py311/python.exe -I -B -u -X utf8 hot_masks_2f.py
"""
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path(sys.executable).resolve().parents[2]
A = ROOT/'runs'/'synth_keep'/'aicup_synth'
SRC = A/'vlm2f_g1'
OUT = A/'vlm2f_g1_masks'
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
    sys.path.insert(0, str(HERE))
    import hot_gan_colour_v2 as h2
    man = json.loads((SRC/'manifest.json').read_bytes())['rows']
    t0 = time.time(); rng = random.Random(20261202); rows = []; maps = []; g61s = {}
    i = 0; fi = 0; order2 = frames[:]; rng.shuffle(order2); npair = 0
    while i < NP:   # 以下到 g61 為止與 vlm_synth_2f.py ① 逐行相同（亂數消耗順序不能動）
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
        # 多存（不消耗亂數）：熱點成分圖層
        hot_full = ns['warp_layer'](ns['layer_for'](sh, kind, amp, True) - ns['layer_for'](sh, kind, amp, False), q1p, G1.shape)
        if npair < 20: g61s[npair] = (g61, q1p, q1n)
        for q, j, pk in ((q1p, jp, 'pos'), (q1n, jn, 'neg')):
            rows.append(dict(row=i, pair=npair, key=f'synth/{stem(k)}/{j}/{pk}_{kind}', quad=q, mode=mode))
            maps.append(h2.rect_gray(hot_full, q, np, cv2) if pk == 'pos' else np.zeros((128, 80), np.float32))
            i += 1
        npair += 1
    print('regenerated', len(rows), 'rows', npair, 'pairs', round(time.time() - t0), 's', flush=True)
    need(len(rows) == len(man), f'row count differs: {len(rows)} vs {len(man)}')
    bad = [r['row'] for r, m in zip(rows, man) if r['key'] != m['key'] or float(np.abs(np.asarray(r['quad']) - np.asarray(m['quad'])).max()) > 2e-3]
    need(not bad, f'regenerated keys/quads differ from vlm2f_g1 manifest at rows {bad[:5]} (n={len(bad)})')
    eq = []
    for p, (g61, qp, qn) in g61s.items():
        f = cv2.imread(str(SRC/'frames'/f'{p:04d}.png'), cv2.IMREAD_GRAYSCALE); need(f is not None and f.shape == g61.shape, f'frame {p} missing or shape differs')
        m = np.zeros(f.shape, np.uint8); cv2.fillPoly(m, [np.round(qp).astype(np.int32), np.round(qn).astype(np.int32)], 1); m = cv2.dilate(m, np.ones((11, 11), np.uint8)) == 0
        eq.append(float((f[m] == g61[m]).mean()))
    need(min(eq) > 0.999, f'pixels outside the two modules differ from vlm2f_g1 frames (min share equal {min(eq):.4f})')
    hot = np.stack(maps).astype(np.float16); pos = np.array([r['key'].split('/')[-1].startswith('pos') for r in rows])
    area = (hot[pos].astype(np.float32) > 5.0).mean((1, 2))
    OUT.mkdir(parents=True); np.savez_compressed(OUT/'layers.npz', hot=hot)
    summ = dict(rows=len(rows), pairs=npair, verify_outside_equal_min=min(eq), pos_rows=int(pos.sum()),
                mask_gt5_area_share_quantiles={'q': [5, 25, 50, 75, 95], 'v': np.percentile(area, [5, 25, 50, 75, 95]).round(4).tolist()},
                pos_rows_with_empty_mask=int((area == 0).sum()), mode_counts={m_: sum(1 for r in rows if r['mode'] == m_)//2 for m_ in ('whole', 'mid', 'none')},
                hot_layer_max_quantiles={'q': [5, 50, 95], 'v': np.percentile(hot[pos].astype(np.float32).max((1, 2)), [5, 50, 95]).round(1).tolist()}, secs=round(time.time() - t0, 1))
    (OUT/'summary.json').write_text(json.dumps(summ, indent=1), encoding='utf-8'); print('summary', json.dumps(summ), flush=True)
    (OUT/'DONE').write_text('DONE exit=0\n', encoding='ascii')


if __name__ == '__main__': main()
