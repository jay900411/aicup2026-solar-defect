"""查表版 to_gray 與暴力最近色版一致性測試（在遠端跑：需要 data/derived/ironbow_lut.json 與一張彩色測試影像）。
用法: python -X utf8 tests/test_ironbow_table.py <ironbow_lut.json> <colored image>"""
import sys, os, time
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from spkit.data.ironbow import IronbowLUT

lut_path, img_path = sys.argv[1], sys.argv[2]
slow = IronbowLUT.load(lut_path, fast=False)
t = time.time(); fast = IronbowLUT.load(lut_path, fast=True); print(f"table load/build {time.time() - t:.1f}s")
img = cv2.imread(img_path, cv2.IMREAD_COLOR)
t = time.time(); a = slow.to_gray(img); ts = time.time() - t
t = time.time(); b = fast.to_gray(img); tf = time.time() - t
diff = np.abs(a.astype(int) - b.astype(int))
print(f"slow {ts:.2f}s fast {tf:.3f}s | pixels differing: {(diff > 0).mean():.6f} max diff {diff.max()}")
assert (diff > 0).mean() < 1e-3 and diff.max() <= 3, "table mismatch"
halo = np.array([[[11, 0, 4], [15, 0, 8], [2, 1, 10], [60, 0, 40]]], np.uint8)
hg = fast.to_gray(halo)
print("halo → gray:", hg.tolist())
assert hg[0, 0] == 0 and hg[0, 1] == 0 and hg[0, 2] == 0 and hg[0, 3] > 0, "black/halo handling"
print("ironbow table test passed")
