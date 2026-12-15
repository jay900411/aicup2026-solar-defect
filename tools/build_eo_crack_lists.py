# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 執行（只寫新資料夾，不動原資料集）。
# 高解析裂縫偵測器的資料：沿用合併偵測器的資料集 data/derived/obb_ALL_mc3（標註完全相同），只取 EO 影像。
# 寫出 data/derived/obb_EO_lists/{train.txt, val.txt, data.yaml}；train/val 是影像絕對路徑清單，標註由 Ultralytics 依 images→labels 自動對應。
import json, os, pathlib, sys

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
SRC, OUT = ROOT/'data/derived/obb_ALL_mc3', ROOT/'data/derived/obb_EO_lists'
if OUT.exists():
    raise SystemExit(f'refusing to overwrite {OUT}')
lists = {}
for split in ('train', 'val'):
    imgs = sorted(p for p in (SRC/'images'/split).glob('EO_*.jpg'))
    missing = [p.name for p in imgs if not (SRC/'labels'/split/(p.stem + '.txt')).exists()]
    if missing:
        raise SystemExit(f'{split}: {len(missing)} EO images have no label file')
    lists[split] = imgs
if (len(lists['train']), len(lists['val'])) != (992, 54):
    raise SystemExit(f"unexpected EO counts {len(lists['train'])}/{len(lists['val'])}")
OUT.mkdir(parents=True)
for split, imgs in lists.items():
    (OUT/f'{split}.txt').write_text('\n'.join(str(p) for p in imgs) + '\n', encoding='utf-8')
(OUT/'data.yaml').write_text(f"path: {OUT}\ntrain: {OUT/'train.txt'}\nval: {OUT/'val.txt'}\nnames:\n  0: solar_panel\n  1: crack\n  2: hotspot\n",
                             encoding='utf-8')
print(json.dumps({'train': len(lists['train']), 'val': len(lists['val']), 'yaml': str((OUT/'data.yaml').relative_to(ROOT))}))
