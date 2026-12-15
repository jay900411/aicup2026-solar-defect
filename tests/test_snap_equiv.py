"""局部版 snap_quads 與參考版（全圖遮罩）一致性與速度測試。
用法: python -X utf8 tests/test_snap_equiv.py <pred json（含 raw）> <影像根（含 train/ 或 test/）> [n]"""
import json, os, sys, time
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.post.mask_snap import snap_quads, snap_quads_reference

pred, root = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 20
raw = json.load(open(pred, encoding="utf-8"))["raw"]
t_new = t_ref = 0.0; maxdiff = 0.0; count_diff = 0
for k in list(raw)[:n]:
    img = cv2.imread(os.path.join(root, *k.split("/")), cv2.IMREAD_COLOR)
    q = [np.asarray(x, np.float32).reshape(4, 2) for x, c in zip(raw[k]["quads"], raw[k]["conf"]) if c >= 0.3]
    t = time.time(); a, sa = snap_quads(img, q); t_new += time.time() - t
    t = time.time(); b, sb = snap_quads_reference(img, q); t_ref += time.time() - t
    if len(a) != len(b) or sa != sb:
        count_diff += 1; continue
    for x, y in zip(a, b):
        maxdiff = max(maxdiff, float(np.abs(np.asarray(x) - np.asarray(y)).max()))
print(f"images={n} new {t_new:.2f}s ref {t_ref:.2f}s speedup {t_ref / max(t_new, 1e-6):.1f}x | images with different count/source: {count_diff} | max coord diff {maxdiff:.4f}")
assert count_diff == 0 and maxdiff < 1e-3, "mismatch"
print("snap equivalence test passed")
