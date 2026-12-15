# 經 stdin 送到 5090（只讀）：回答「正常 EO：正常 IR：熱點：裂縫」在各訓練集的比例（含資料增強後）。
# 1) 原始訓練標註（labelme）：依模態、類別數物件與影像。
# 2) 分類器切片清單 crops_rect/manifest_{IR,EO}.csv：依類別數列數與模組數（每模組幾列）。
# 3) 正式分類器存檔（B＝ir_rect_noctx_all/ep12、EO 裂縫＝eo_rect_all/last）裡存的訓練設定。
# 4) 正式偵測器（ir_foldA、eo_foldA）的訓練資料集：類別名稱、train／val 影像數、各類物件數、Ironbow 往返副本數。
# 5) 合成實驗 2f、2gsxb 的訓練切片：依類別與來源（真實／合成種類）數列數。
import collections, csv, glob, json, os, sys, pathlib
ROOT = pathlib.Path(sys.executable).parents[2]
out = {}
# 1) labelme
TR = ROOT / 'data/train/9_16_train_set/train'
lab = collections.Counter(); imgs = collections.Counter(); bad = 0
for p in TR.rglob('*.json'):
    s = str(p).replace('\\', '/')
    mod = 'EO' if '/EO/' in s else ('IR' if '/IR/' in s else '?')
    try:
        d = json.loads(p.read_text(encoding='utf-8'))
    except Exception:  # noqa: BLE001
        bad += 1; continue
    imgs[mod] += 1
    for sh in d.get('shapes', []):
        lab[(mod, sh.get('label'))] += 1
out['labelme'] = {'images': dict(imgs), 'objects': {f'{m}|{l}': n for (m, l), n in sorted(lab.items())}, 'unreadable': bad}
# 2) crops_rect manifests
man = {}
for mod in ('IR', 'EO'):
    f = ROOT / f'data/derived/crops_rect/manifest_{mod}.csv'
    if not f.exists():
        man[mod] = 'missing'; continue
    rows = list(csv.DictReader(open(f, encoding='utf-8')))
    c = collections.Counter(r['label'] for r in rows)
    mods = collections.defaultdict(set)
    for r in rows:
        mods[r['label']].add((r.get('frame') or r.get('key'), int(r['obj']) // 2))
    man[mod] = {'columns': list(rows[0].keys())[:20], 'rows_by_label': dict(c), 'modules_by_label': {k: len(v) for k, v in mods.items()}, 'n_rows': len(rows)}
out['crops_rect'] = man
# 3) checkpoint meta
import torch  # noqa: E402
meta = {}
for rel in ('runs/cls/ir_rect_noctx_all/ep12.pt', 'runs/cls/eo_rect_all/last.pt'):
    ck = torch.load(ROOT / rel, map_location='cpu', weights_only=False)
    meta[rel] = {k: (v if isinstance(v, (int, float, str, bool, list, tuple, type(None))) else str(type(v))) for k, v in ck.items() if k not in ('model', 'state_dict')}
out['ckpt_meta'] = meta
# 4) detector datasets
det = {}
for run in ('ir_foldA', 'eo_foldA'):
    a = ROOT / f'runs/det/{run}/args.yaml'
    kv = {}
    for line in a.read_text(encoding='utf-8', errors='replace').splitlines():
        if ':' in line:
            k, v = line.split(':', 1); kv[k.strip()] = v.strip()
    dy = pathlib.Path(kv.get('data', ''))
    info = {'data_yaml': dy.name, 'parent': dy.parent.name, 'epochs': kv.get('epochs'), 'imgsz': kv.get('imgsz'), 'batch': kv.get('batch')}
    if dy.exists():
        txt = dy.read_text(encoding='utf-8', errors='replace'); info['yaml'] = txt[:400]
        base = dy.parent
        for split in ('train', 'val'):
            ld = base / 'labels' / split
            if not ld.exists():
                cand = [x for x in base.rglob('labels') if (x / split).exists()]
                ld = cand[0] / split if cand else ld
            files = list(ld.glob('*.txt')) if ld.exists() else []
            cls = collections.Counter()
            for t in files:
                for line in t.read_text(encoding='utf-8', errors='replace').splitlines():
                    if line.strip():
                        cls[line.split()[0]] += 1
            names = [t.stem for t in files]
            info[split] = {'images': len(files), 'objects_by_class': dict(cls),
                           'roundtrip_like': sum(any(s in n.lower() for s in ('rt', 'ironbow', 'roundtrip', '_ib')) for n in names), 'name_examples': names[:3] + names[-3:]}
    det[run] = info
out['detectors'] = det
# 5) synthesis arms' crops
syn = {}
S = ROOT / 'runs/synth_keep/aicup_synth'
for name in ('merged2f_native', 'merged2f_s61', 'merged2gsx_native', 'merged2gsxb_s61'):
    d = S / name
    if not d.exists():
        syn[name] = 'missing'; continue
    info = {'files': sorted([p.name, round(p.stat().st_size / 1e6)] for p in d.iterdir() if p.is_file())}
    for mf in d.glob('manifest*.csv'):
        rows = list(csv.DictReader(open(mf, encoding='utf-8')))
        cols = list(rows[0].keys()) if rows else []
        info[mf.name] = {'columns': cols[:24], 'n': len(rows), 'by_label': dict(collections.Counter(r.get('label') for r in rows))}
        for col in ('kind', 'src', 'source', 'synth', 'syn_kind', 'origin', 'group'):
            if col in cols:
                info[mf.name][f'by_{col}'] = {f'{a}|{b}': n for (a, b), n in collections.Counter((r.get('label'), r.get(col)) for r in rows).most_common(30)}
    syn[name] = info
out['synth'] = syn
print(json.dumps(out, ensure_ascii=False, default=str))
