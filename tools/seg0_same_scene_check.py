# 用法：經 stdin 串在 tools/seg0_tracks.py 後面送到 5090 執行（沿用它的 align、centers、groups 等定義），唯讀、只用 CPU。
# 檢查段 0「模組數相同的影格」是不是同一個場景：對位後，同一位置模組的平均亮度在兩張影格之間的相關係數。
# 同一場景（只是重拍）應接近 1；同一案場、相同構圖的不同區塊應接近 0。對照組：故意錯開一個模組的對應。
# 只讀測試影像與我們自己的偵測框，不讀任何標註。
import cv2
sys.path.insert(0, str(ROOT/'code_releases'/'combo-b111890'/'src'))
from spkit.predict_obb import load_image_for_model
from spkit.data.ironbow import IronbowLUT

lut = IronbowLUT.load(str(ROOT/'data/derived/ironbow_lut.json'))
test_root = ROOT/'data/test/9_30_test_set'


def module_means(k):
    img = load_image_for_model(str(test_root/k), lut)
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    out = []
    for o in det_ir[k]:
        p = np.asarray(o['points'], float); c = p.mean(0); q = (c + 0.5 * (p - c)).astype(np.int32)  # 中心一半的區域
        m = np.zeros(g.shape, np.uint8); cv2.fillConvexPoly(m, q, 1)
        out.append(float(g[m.astype(bool)].mean()) if m.any() else float('nan'))
    return np.array(out)


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 5 else float('nan')


check = {}
for n_mod, ks in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:4]:
    ref = ks[0]; c_ref = centers(ref); short = float(np.median(sides(ref)[:, 1])); m_ref = module_means(ref)
    rs, rs_shift = [], []
    for k in ks[1:]:
        res = align(c_ref, centers(k), short)
        if res is None:
            continue
        m_k = module_means(k)
        pairs = res[0]
        a = np.array([m_ref[i] for i, j, _ in pairs]); b = np.array([m_k[j] for i, j, _ in pairs])
        rs.append(corr(a, b))
        rs_shift.append(corr(a[:-1], b[1:]))  # 對照：錯開一個的對應
    check[str(n_mod)] = {'frames': len(ks), 'r_aligned_median_min_max': [round(float(np.nanmedian(rs)), 3), round(float(np.nanmin(rs)), 3), round(float(np.nanmax(rs)), 3)],
                         'r_shifted_by_one_median': round(float(np.nanmedian(rs_shift)), 3),
                         'pairs_with_r_above_0.9': int(np.sum(np.array(rs) > 0.9)), 'pairs': len(rs)}
print('SAME_SCENE_CHECK', json.dumps(check, ensure_ascii=False))
