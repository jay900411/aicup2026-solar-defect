# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行。
# 測試集的重複取景程度：每個航段有幾張影格、IR 是偽彩色還是灰階、每張影格偵測到的模組數（模組數相同大致代表同一種取景），
# 以及 v10 去掉那 128 個之後的熱點在各航段的數量。用來估計「跨影格一致」對熱點能幫多少。只用測試影像推論與我們自己的預測。
import collections, json, os, pathlib, sys

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
det_ir_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det_ir = det_ir_doc['pred']
colored = {k: v['colored'] for k, v in det_ir_doc['raw'].items()}
v10 = load(ROOT/'runs/submit/v10/submission.json')
stem_ir = {pathlib.Path(k).stem: k for k in det_ir}
out = {}
for sg in load(ROOT/'runs/explore/test_segments.json'):
    ks = [stem_ir[f] for f in sg['frames'] if f in stem_ir]
    if not ks:
        continue
    n_mod = collections.Counter(len(det_ir[k]) for k in ks)
    hot = sum(o['label'] == 'hotspot' for k in ks for o in v10[k])
    out[str(sg['seg'])] = {'frames': len(ks), 'colored': sum(colored[k] for k in ks),
                           'module_count_groups(top5)': n_mod.most_common(5), 'distinct_module_counts': len(n_mod),
                           'modules': sum(len(det_ir[k]) for k in ks), 'v10_hotspots': hot}
print(json.dumps(out, ensure_ascii=False, indent=1))
