# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（只用 CPU；寫新檔、不覆寫）。可加 OUT_DIR。
# 留一群檢驗用：把評估器的 9 個量測群（定義和 tools/seg0_score_eval.py 相同）各自的段 0 成員寫成
# <OUT_DIR>/band_<名稱>.json（{"positions": [[影像鍵, 物件序], ...]}），給 selftrain_seg0.py --lobo-positions 用；
# 另寫 <OUT_DIR>/bands_rates.json（{名稱: {"positions": ..., "rate": 實測命中率}}），給從標籤比例學習用。
import json, os, pathlib, sys
ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
sys.path.insert(0, str(ROOT/'code_releases/combo-b111890/src'))
from spkit.ir_band_selection import anchor_threshold, select_band, select_vlm_band  # noqa: E402

OUT_DIR = ROOT/globals().get('OUT_DIR', 'runs/research_20261113/lobo')
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
det_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det = det_doc['pred']
colored = {k: v['colored'] for k, v in det_doc['raw'].items()}
cls = load(ROOT/'runs/submit/v5c/cls_ir.json'); rel_doc = load(ROOT/'runs/submit/v3/relhot_ir.json')
vlm = load(ROOT/'runs/research_20261109/vlm_ir_full_out.json')['scores']
v5c = load(ROOT/'runs/submit/v5c/submission.json')
chosen = lambda p: {(k, int(x['obj'])) for k, rows in p.items() for x in rows if x['p_det'] == 1.0}
t = anchor_threshold(det, cls, colored, vlm, quantile=0.2)
top = {cap: chosen(select_vlm_band(det, cls, rel_doc, colored, vlm, threshold=t, cnn_high=0.001, rel_max=0.5, cap=cap, min_size=100)[0])
       for cap in (400, 800, 1200)}
low = chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.01, cnn_high=0.05)) | \
    chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.001, cnn_high=0.01))
dis = {(k, i) for k, i in low if vlm[k][i] < t}
vlm2, band3, v9d = top[800] - top[400], top[1200] - top[800], top[400]
v9c = chosen(select_band(det, cls, rel_doc, colored, cnn_low=0.0, cnn_high=0.001, rel_min=0.5))
st129 = {(k, int(i)) for k, i in load(ROOT/'runs/selftrain_seg0_r2/file3_candidates.json')['positions']} - dis - vlm2 - band3
nb = load(ROOT/'runs/selftrain_seg0_r2/next_batch.json')
rem321 = {(k, int(i)) for k, i in nb['remove']}; add100 = {(k, int(i)) for k, i in nb['add']}
rm216, rm105 = rem321 & v9d, rem321 - v9d
c210 = {(k, int(i)) for k, i in load(ROOT/'runs/featmodel_seg0_r1/c_batch_final.json')['add']}
c05 = {(k, i) for k in det for i, o in enumerate(v5c[k]) if o['label'] == 'hotspot' and colored[k]}
agree = low - dis
seg0 = set(load(ROOT/'runs/selftrain_seg0_r2/summary.json')['fold_of_frame'])
BANDS = {'c05': (c05, 0.82), 'agree': (agree, 0.616), 'dis': (dis, 0.189), 'vlm2': (vlm2, 0.092), 'v9c': (v9c, 0.26),
         'v9d': (v9d, 0.33), 'st129': (st129, 0.445), 'rm105': (rm105, 0.180), 'c210': (c210, 0.200), 'add100': (add100, None)}
OUT_DIR.mkdir(parents=True, exist_ok=True)
sizes, rates = {}, {}
for name, (s, r) in BANDS.items():
    pos = sorted([k, int(i)] for k, i in s if k in seg0)
    sizes[name] = len(pos)
    p = OUT_DIR/f'band_{name}.json'
    if not p.exists():
        p.write_text(json.dumps({'positions': pos}), encoding='utf-8')
    if r is not None:
        rates[name] = {'positions': pos, 'rate': r}
p = OUT_DIR/'bands_rates.json'
if not p.exists():
    p.write_text(json.dumps(rates), encoding='utf-8')
print('LOBO_BANDS', json.dumps({'sizes': sizes, 'out': str(OUT_DIR.relative_to(ROOT))}))
