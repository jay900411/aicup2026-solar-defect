"""Ultralytics NMS 時間上限的防護。

Ultralytics 的 non_max_suppression 有時間上限（2 s＋0.05 s×批次大小），超過就停止處理該批剩下的影像，
那些影像的框被截斷或歸零，而且只印一行 WARNING、不報錯。GPU 忙的時候，模組密集的影像就會觸發。
2026-11-06 的 v2 第一次產生時，就因此在 13 張測試影像掉了大部分框。

patch_nms_time_limit() 做兩件事：
1. 把上限拉到實際上不會觸發（每張影像 60 s）。
2. 若仍出現時間上限警告（例如別的呼叫路徑），直接拋出錯誤，不允許靜默掉框。
所有跑 YOLO 推論、驗證、訓練的程式，在建立模型之前都要先呼叫它。
"""
import functools
import logging

_PATCHED = {"done": False}


class NmsTruncatedError(RuntimeError):
    pass


class _FailOnNmsTimeLimit(logging.Handler):
    def emit(self, record):
        if "NMS time limit" in record.getMessage():
            raise NmsTruncatedError("Ultralytics NMS 超過時間上限，偵測結果已被截斷；不可使用這次輸出")


def patch_nms_time_limit(max_time_img: float = 60.0) -> None:
    if _PATCHED["done"]:
        return
    from ultralytics.utils import nms as N
    from ultralytics.utils import LOGGER
    orig = N.non_max_suppression

    @functools.wraps(orig)
    def wrapped(*args, **kw):
        kw["max_time_img"] = max(float(kw.get("max_time_img", 0.05)), max_time_img)
        return orig(*args, **kw)

    N.non_max_suppression = wrapped
    LOGGER.addHandler(_FailOnNmsTimeLimit())
    _PATCHED["done"] = True
