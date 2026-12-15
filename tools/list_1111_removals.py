# 用法：經 stdin 送到 5090，以 `python -I -B -X utf8 -` 唯讀執行。輸出 11/11 兩份移除量測的位置清單（JSON）：
#   crack_unconfirmed：v5c 的裂縫中，新偵測器在 1280（每框只留最高分類別）和 1600（每類各自保留）都 <0.25 的，
#                      包括 baseline 獨有的與只有 CNN 判的；
#   gray_disagree：v10 的灰階熱點中，新偵測器（1280，每類各自保留）<0.05 的。
# 只用測試影像推論與我們自己的預測，不讀任何標註。
import json, os, pathlib, sys

ROOT = pathlib.Path(os.environ.get('SP_ROOT') or pathlib.Path(sys.executable).parents[2])
load = lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
det_eo = load(ROOT/'runs/submit/v5c/det_eo_base.json')['pred']
det_ir_doc = load(ROOT/'runs/submit/v5c/det_ir.json'); det_ir = det_ir_doc['pred']
colored = {k: v['colored'] for k, v in det_ir_doc['raw'].items()}
J = load(ROOT/'runs/research_20261110/joint_mc3_test_scores.json')['scores']['argmax']
V = load(ROOT/'runs/research_20261110/joint_mc3_variants.json')['scores']
v5c = load(ROOT/'runs/submit/v5c/submission.json'); v10 = load(ROOT/'runs/submit/v10/submission.json')
crack = sorted([k, i] for k in det_eo for i, o in enumerate(v5c[k]) if o['label'] == 'crack'
               and J[k][i] < 0.25 and V['EO_1600']['IoU>=0.5'][k][i] < 0.25)
gray = sorted([k, i] for k in det_ir for i, o in enumerate(v10[k]) if o['label'] == 'hotspot' and not colored[k]
              and V['IR_A_gray1280']['IoU>=0.5'][k][i] < 0.05)
print(json.dumps({'crack_unconfirmed': crack, 'gray_disagree': gray}, ensure_ascii=False))
