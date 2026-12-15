"""逐邊貼齊的合成場景測試（需 cv2、numpy、shapely；在 5090 的 py311 環境執行）。

場景以「非黑＝標註框聯集」的規則畫出：模組填灰 150、背景塗黑，與資料集一致。
cv2.fillPoly 會把落在多邊形邊上的像素也填進去，遮罩因此比多邊形每邊多 0.5 像素，所以合成場景用 outer_offset=-0.5；
真實資料的慣例另外用訓練集校準。
"""
import random

import cv2
import numpy as np
from shapely.geometry import Polygon

from spkit.post.edge_snap import edge_snap as _edge_snap, fill_small_holes

OFF = -0.5


def edge_snap(img, quads, **kw):
    kw.setdefault('outer_offset', OFF)
    return _edge_snap(img, quads, **kw)


def iou(a, b):
    pa, pb = Polygon(a), Polygon(b)
    inter = pa.intersection(pb).area
    return inter / (pa.area + pb.area - inter)


def canvas(polys, h=200, w=300, value=150):
    img = np.zeros((h, w, 3), np.uint8)
    for p in polys:
        cv2.fillPoly(img, [np.round(np.asarray(p, np.float32)).astype(np.int32)], (value, value, value))
    return img


def rect(x0, y0, w, h):
    return np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]], np.float64)


def jitter(q, rng, amp):
    return q + np.array([[rng.uniform(-amp, amp), rng.uniform(-amp, amp)] for _ in range(4)])


def test_isolated_module_recovers_mask_boundary():
    gt = rect(60.0, 50.0, 60.0, 35.0)
    img = canvas([gt])
    det = gt.copy(); det = det.mean(0) + (det - det.mean(0)) * 0.95 + np.array([1.5, -1.0])
    out, info = edge_snap(img, [det])
    assert info[0]['status'] == 'snapped' and info[0]['edges'] == 'oooo', info
    assert iou(out[0], gt) > 0.97 > iou(det, gt), (iou(out[0], gt), iou(det, gt))


def test_blob_uses_midlines_and_improves():
    rng = random.Random(0)
    gts = [rect(30.0 + c * 40.0, 40.0 + r * 25.0, 40.0, 25.0) for r in range(2) for c in range(4)]
    img = canvas(gts)
    dets = [jitter(g, rng, 2.0) for g in gts]
    out, info = edge_snap(img, dets)
    before = np.mean([iou(d, g) for d, g in zip(dets, gts)])
    after = np.mean([iou(o, g) for o, g in zip(out, gts)])
    assert after > before + 0.02 and after > 0.95, (before, after)
    assert any('m' in str(x['edges']) for x in info)
    assert len(out) == len(dets)


def test_perspective_trapezoids():
    rng = random.Random(1)
    gts = []
    for c in range(5):
        x0, x1 = 40.0 + c * 36.0, 40.0 + (c + 1) * 36.0
        gts.append(np.array([[x0 + 0.15 * (x0 - 40), 60.0], [x1 + 0.15 * (x1 - 40), 60.0], [x1, 100.0], [x0, 100.0]]))
    img = canvas(gts)
    dets = [jitter(g, rng, 1.5) for g in gts]
    out, _ = edge_snap(img, dets)
    before = np.mean([iou(d, g) for d, g in zip(dets, gts)])
    after = np.mean([iou(o, g) for o, g in zip(out, gts)])
    assert after > before, (before, after)


def test_small_hole_is_filled():
    gt = rect(80.0, 60.0, 60.0, 35.0)
    img = canvas([gt]); img[75:78, 105:108] = 0
    m = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) > 8).astype(np.uint8)
    assert fill_small_holes(m, 50)[76, 106] == 1
    det = gt + np.array([1.2, 0.8])
    out, info = edge_snap(img, [det])
    assert info[0]['status'] == 'snapped' and iou(out[0], gt) > 0.97, (info, iou(out[0], gt))


def test_one_to_one_and_untouched_cases():
    gt = rect(60.0, 50.0, 60.0, 35.0)
    img = canvas([gt])
    in_black = rect(200.0, 150.0, 40.0, 25.0)
    tri = np.array([[10.0, 10.0], [20.0, 10.0], [15.0, 18.0]])
    out, info = edge_snap(img, [in_black, gt + 1.0, tri])
    assert len(out) == 3
    assert np.allclose(out[0], in_black) and info[0]['status'] == 'keep_black'
    assert np.allclose(out[2], tri)


if __name__ == '__main__':
    import sys
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn(); print('PASS', name)
            except AssertionError as e:
                fails += 1; print('FAIL', name, e)
    sys.exit(1 if fails else 0)
