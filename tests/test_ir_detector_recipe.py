"""以原始模型分數重播 v5 / IR-detector-only，證明不是靠逐例改提交內容。
遠端用法：python -I tests/test_ir_detector_recipe.py <vision root>
"""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from spkit.assemble import assemble
from spkit.vlm_submission import load_json_strict,_validate_classifier

root=Path(sys.argv[1]); source=root/'runs/submit/v5'
load=load_json_strict
det_eo=load(source/'det_eo_base.json')['pred']; det_ir=load(source/'det_ir_base.json')['pred']
cls_eo=load(source/'cls_eo.json'); cls_ir=load(source/'cls_ir.json')
_validate_classifier(det_eo,cls_eo,'EO')
_validate_classifier(load(source/'det_ir.json')['pred'],cls_ir,'original IR')
args=dict(det_eo=det_eo,cls_eo=cls_eo,det_ir=det_ir,cls_ir=cls_ir,
          sentences=load(root/'data/derived/canonical_sentences.json'),thr_crack=.5,cat_mode='rule',round_coords=1,
          pdet_eo=load(source/'pdet_eo_base.json'),pdet_ir=load(source/'pdet_ir_base.json'),
          thr_det_crack=.5,thr_det_hot=.5,rule_cls_ir=cls_ir,rule_thr_hot=.5)
for tag,threshold in [('v5',.05),('v7_ir_detector',1.1)]:
    # 1.1 是停用 CNN 異常來源的固定 sentinel；其機率已驗證落在 [0,1]，不是新門檻搜尋。
    generated=assemble(thr_hot=threshold,**args)
    clean={k:[{field:value for field,value in obj.items() if field!='cat'} for obj in objects] for k,objects in generated.items()}
    reference=load(root/'runs/submit'/tag/'submission.json')
    if clean!=reference: raise AssertionError(f'{tag} cannot be reproduced directly from model outputs')
    print('MODEL_OUTPUT_REPLAY_PASSED',tag,'images',len(clean),'objects',sum(map(len,clean.values())),flush=True)
print('IR detector recipe integration test passed',flush=True)
