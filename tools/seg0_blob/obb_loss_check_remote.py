# 經 stdin 送到 5090（只讀）：裝在 py311 的 ultralytics 版本，以及 OBB 的框損失用什麼（找 RotatedBboxLoss 裡呼叫的函式）。
import inspect, json, re
import ultralytics
from ultralytics.utils import loss as L
out = {'ultralytics': ultralytics.__version__}
src = inspect.getsource(L.RotatedBboxLoss) if hasattr(L, 'RotatedBboxLoss') else ''
out['RotatedBboxLoss_calls'] = sorted(set(re.findall(r'(probiou|bbox_iou|kld|gwd|ciou|CIoU)', src)))
out['RotatedBboxLoss_head'] = src[:600]
print(json.dumps(out, ensure_ascii=False))
