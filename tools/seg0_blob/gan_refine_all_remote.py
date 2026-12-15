# 經 stdin 送到 5090：用挑中的產生器（G_ema）精修兩份切片的第 0 通道（第 1 通道原樣；原本 ≤8 的黑像素不動；清單逐字複製）：
#   (1) 訓練用：runs/synth_keep/aicup_synth/merged2f_s61（2f 臂，61,814 列）→ merged2f_s61gan
#   (2) 留出評分用：data/derived/crops_rect_simhe_s61（訓練集真實切片的段 0 尺度版）→ crops_rect_simhe_s61gan（只報，不過濾）
# 12/01 g1 的圖經目視核可拿來訓練：正常板子上有些也會做出亮點，但那些正像模型會判錯的例子，所以照樣用正常標籤訓練。
#   標記處理（只對訓練用那份）：
#   - 正常列（合成負例、真實正常）：一律用精修後的圖、維持正常標籤（多出的亮斑當難例）。
#   - 熱點列（合成熱點、真實熱點）：用 2f 三個全資料權重（g1 逐張標記檢查的同一個裁判）打精修後的圖，平均熱點機率 <0.5
#     ＝熱點被抹掉，這些列改回精修前的原圖，免得教模型「沒有熱點的板子＝熱點」。
# 只產生資料，不訓練分類器。已存在就拒絕。用法：把檔頭 CFG 換成設定名。印出各類改回原圖的個數。
import csv, json, pathlib, shutil, subprocess, sys
import numpy as np, torch
CFG = '__CFG__'
# 12/01 07:56 起可調（本機用 sed 換）：OUT＝訓練用那份的輸出名；FILTER＝熱點列被裁判判成不熱就改回原圖；HOLD＝也做留出評分用那份。
#   12/01：第二版不過濾（裁判判成不熱 ≠ 熱點真的被抹掉，沒量過，而且精修前的原圖品質很差，不適合換回）。
OUT, FILTER, HOLD = '__OUT__', __FILTER__, __HOLD__
ROOT = pathlib.Path(sys.executable).parents[2]
A = ROOT / 'runs' / 'synth_keep' / 'aicup_synth'
REL = ROOT / 'code_releases' / 'hardneg-fb291de'
SETS = [(A / 'merged2f_s61', A / OUT, FILTER)] + ([(ROOT / 'data/derived/crops_rect_simhe_s61', ROOT / 'data/derived/crops_rect_simhe_s61gan', False)] if HOLD else [])
for _, o, _f in SETS:
    if o.exists():
        raise SystemExit('exists: ' + str(o))
# 12/01 07:31 起跑那次的教訓：第一次用每批 1,024 張，G 的中間層占到 8.7 GB 專用＋27 GB 擠到系統記憶體，同時在跑的三組訓練一起卡住。
#   改成每批 64 張（實測前估約 2 GB），開跑前確認可用顯存 ≥4 GB；跑完第一批印出這支程序的峰值顯存。
BS = 64
import subprocess as _sp  # noqa: E402
_u, _t = [float(x) for x in _sp.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip().splitlines()[0].split(',')[:2]]
if (_t - _u) / 1024 < 4:
    raise SystemExit('not enough free VRAM: %.1f GB' % ((_t - _u) / 1024))
m = json.loads((A / 'gan2f' / CFG / 'metrics.json').read_text(encoding='utf-8'))['cfg']
# 12/01：第二階段的組（cond_*）——尺寸從起點（init，通常 g1）讀；有 two_g 時熱點列用 G_ema.pt、正常列用 Gn_ema.pt。
TWO = bool(m.get('two_g'))
if 'ngf' not in m:
    m = dict(m, **{k: v for k, v in json.loads((A / 'gan2f' / m['init'] / 'metrics.json').read_text(encoding='utf-8'))['cfg'].items() if k in ('ngf', 'nb')})
src = (REL / 'gan_refine_2f.py').read_text(encoding='utf-8')
ns = {}
exec('import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n' + src[src.index('class ResBlock'):src.index('def d_net')], ns)
G = ns['Gen'](m['ngf'], m['nb']).cuda(); G.load_state_dict(torch.load(A / 'gan2f' / CFG / 'G_ema.pt', map_location='cuda')); G.eval()
Gn = G
if TWO:
    Gn = ns['Gen'](m['ngf'], m['nb']).cuda(); Gn.load_state_dict(torch.load(A / 'gan2f' / CFG / 'Gn_ema.pt', map_location='cuda')); Gn.eval()
rep = {'cfg': CFG, 'two_g': TWO}
for s_dir, o_dir, do_filter in SETS:
    sim = np.load(s_dir / 'crops_IR.npy', mmap_mode='r')
    o_dir.mkdir()
    out = np.lib.format.open_memmap(o_dir / 'crops_IR.npy', mode='w+', dtype=np.uint8, shape=sim.shape)
    labs = np.array([rw['label'] == 'hotspot' for rw in csv.DictReader(open(s_dir / 'manifest_IR.csv', encoding='utf-8'))])
    assert len(labs) == sim.shape[0]
    with torch.no_grad():
        for i in range(0, sim.shape[0], BS):
            blk = np.asarray(sim[i:i + BS]); x8 = torch.from_numpy(np.ascontiguousarray(blk[:, 0])).cuda()
            x = (x8.float() / 127.5 - 1.0).unsqueeze(1)
            if TWO:  # 熱點列走熱點產生器、正常列走正常產生器
                hm = torch.from_numpy(labs[i:i + BS]).cuda().view(-1, 1, 1, 1)
                y = torch.where(hm, G(x), Gn(x))
            else:
                y = G(x)
            y = torch.where((x8 <= 8).unsqueeze(1), x, y)
            y8 = ((y.squeeze(1) + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            blk = blk.copy(); blk[:, 0] = y8; out[i:i + len(blk)] = blk
            if i == 0:
                print('peak VRAM after first batch %.2f GB' % (torch.cuda.max_memory_allocated() / 2 ** 30), flush=True)
    out.flush()
    shutil.copyfile(s_dir / 'manifest_IR.csv', o_dir / 'manifest_IR.csv')
    r = {'rows': int(sim.shape[0])}
    if do_filter:
        rows = list(csv.DictReader(open(s_dir / 'manifest_IR.csv', encoding='utf-8')))
        fields = list(rows[0].keys())
        hot = [n for n, rw in enumerate(rows) if rw['label'] == 'hotspot']
        tmp = o_dir.parent / (o_dir.name + '_hotcheck'); tmp.mkdir()
        np.save(tmp / 'crops_IR.npy', np.asarray(out[hot]))
        with open(tmp / 'manifest_IR.csv', 'w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
            for j, n in enumerate(hot):
                rw = dict(rows[n]); rw['idx'] = str(j); w.writerow(rw)
        ps = []
        for s in '012':
            js = tmp / f'after_s{s}.json'
            rc = subprocess.run([sys.executable, '-B', '-X', 'utf8', str(REL / 'src/spkit/classify_crops.py'), '--weights', str(A / 'arm2b_2f' / f'w_all_s{s}' / 'last.pt'),
                                 '--crops', str(tmp), '--mod', 'IR', '--out', str(js)], capture_output=True, text=True)
            if rc.returncode != 0:
                raise SystemExit('classify failed: ' + rc.stderr[-400:])
            d = json.loads(js.read_text(encoding='utf-8'))
            mp = {(k, int(e['obj'])): float(e['lp_cls'][1]) for k, lst in d.items() for e in lst}
            ps.append([mp[(rows[n]['key'], int(rows[n]['obj']))] for n in hot])
        p = np.exp(np.array(ps)).mean(0)
        back = [n for n, pv in zip(hot, p) if pv < 0.5]
        for n in back:
            out[n, 0] = sim[n, 0]
        out.flush()
        kinds = {}
        for n in hot:
            k = rows[n]['key'].split('/')[-1] if rows[n]['key'].startswith('synth') else 'real_hot'
            kinds.setdefault(k, [0, 0]); kinds[k][0] += 1
        for n in back:
            k = rows[n]['key'].split('/')[-1] if rows[n]['key'].startswith('synth') else 'real_hot'
            kinds[k][1] += 1
        r.update({'hot_rows': len(hot), 'restored_to_original': len(back), 'by_kind_[total,restored]': kinds})
        (o_dir / 'restored_rows.json').write_text(json.dumps(back), encoding='utf-8')
    del out
    chk = np.load(o_dir / 'crops_IR.npy', mmap_mode='r'); a0 = np.asarray(sim[:2000]); b0 = np.asarray(chk[:2000])
    r.update({'ch1_same_first2000': bool(np.array_equal(a0[:, 1], b0[:, 1])),
              'black_same_first2000': bool(np.array_equal(b0[:, 0][a0[:, 0] <= 8], a0[:, 0][a0[:, 0] <= 8])),
              'mean_abs_change_first2000': round(float(np.abs(b0[:, 0].astype(int) - a0[:, 0].astype(int)).mean()), 3)})
    (o_dir / 'DONE_REFINE').write_text(json.dumps(dict(r, cfg=CFG)), encoding='utf-8')
    rep[o_dir.name] = r
print('done', json.dumps(rep, ensure_ascii=False))
