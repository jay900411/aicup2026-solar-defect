# #118 關卡一（11/29 01:1x，看結果前寫死）：IR／EO 模組框的雙向配對能不能在段 0 逐張找到單一高峰。
# 只用自家提交檔（v34k）的框中心；不讀影像、不讀標註。
# 分數＝雙向 Jaccard：配上的 IR 中心數 ÷（IR 中心數＋落在 IR 視野內的 EO 中心數−配上數）。
#   IR 視野內有 EO 框卻沒有 IR 框、IR 框沒有 EO 對應，都會扣分 → 陣列邊界、缺片、通道會打破週期。
# 變換：沿用 11/19 的整段變換（縮放 2.368、平移 (240, −68)），每張影格在 ±240 EO 像素（步長 4）裡搜尋平移。
# 歧義：離最佳 ≥0.6 個 EO 模組短邊的第二高峰，Jaccard ≥0.9×最佳 → 這張有歧義。
# 判準（寫死）：熱點旗標落在「沒有歧義」影格的比例 ≥0.8 → 過；<0.8 → #118 關掉，改做 #64、#120。
import collections, json, math, os, pathlib, statistics
up = pathlib.Path.home() / 'Downloads/aicup_upload'
W = pathlib.Path(__file__).resolve().parents[2]
sub = json.loads((up / 'v34k_v34i60_plus_leftband37/submission.json').read_text(encoding='utf-8'))
segs = json.loads((W / 'docs/ops/test_segments.json').read_text(encoding='utf-8'))
seg0 = sorted(next(s for s in segs if s['seg'] == 0)['frames'])
SC, TX, TY = 2.368, 240.0, -68.0
cen = lambda p: (sum(q[0] for q in p) / len(p), sum(q[1] for q in p) / len(p))  # noqa: E731


def short_side(p):
    return min(math.dist(p[i], p[(i + 1) % len(p)]) for i in range(len(p)))


# IR 影像尺寸：取段 0 所有 IR 頂點的最大座標（框會貼到影像邊）
mx = max(q[0] for fr in seg0 for o in sub[f'test/IR/image/{fr}.jpg'] for q in o['points'])
my = max(q[1] for fr in seg0 for o in sub[f'test/IR/image/{fr}.jpg'] for q in o['points'])
print('段 0 IR 頂點最大座標', round(mx, 1), round(my, 1))
IW, IH = (640, 512) if mx <= 640.5 and my <= 512.5 else (math.ceil(mx), math.ceil(my))
rows = []; hot_ok = hot_all = 0
for fr in seg0:
    ir_objs = sub[f'test/IR/image/{fr}.jpg']; eo_objs = sub[f'test/EO/image/{fr}.jpg']
    IR = [cen(o['points']) for o in ir_objs]; nh = sum(o['label'] == 'hotspot' for o in ir_objs)
    EO = [cen(o['points']) for o in eo_objs]
    if not IR or not EO:
        rows.append((fr, None)); hot_all += nh; continue
    s = statistics.median(short_side(o['points']) for o in eo_objs)
    tol = 0.3 * s; cell = tol
    Hh = collections.defaultdict(list)
    for j, (ex, ey) in enumerate(EO):
        Hh[(int(ex // cell), int(ey // cell))].append((ex, ey, j))

    def match_count(dx, dy):
        used = set(); m = 0
        for x, y in IR:
            px, py = SC * x + TX + dx, SC * y + TY + dy
            cx, cy = int(px // cell), int(py // cell); hit = None
            for ix in (cx - 1, cx, cx + 1):
                for iy in (cy - 1, cy, cy + 1):
                    for ex, ey, j in Hh.get((ix, iy), ()):
                        if j not in used and (px - ex) ** 2 + (py - ey) ** 2 < tol * tol:
                            hit = j; break
                    if hit is not None:
                        break
                if hit is not None:
                    break
            if hit is not None:
                used.add(hit); m += 1
        # IR 視野（縮半個模組，避開邊上切到一半的模組）裡「沒配上」的 EO 中心數（01:15 修正：原本用全部 EO 數再減配上數，
        # 邊上配上、卻在縮小視野外的 EO 會讓 Jaccard 超過 1）
        x0, y0 = TX + dx + 0.5 * s, TY + dy + 0.5 * s; x1, y1 = SC * IW + TX + dx - 0.5 * s, SC * IH + TY + dy - 0.5 * s
        n_eo_free = sum(1 for j, (ex, ey) in enumerate(EO) if j not in used and x0 <= ex <= x1 and y0 <= ey <= y1)
        return m / max(1, len(IR) + n_eo_free)
    grid = {(dx, dy): match_count(dx, dy) for dx in range(-240, 241, 4) for dy in range(-240, 241, 4)}
    (bdx, bdy), bj = max(grid.items(), key=lambda kv: kv[1])
    second = max((v for (dx, dy), v in grid.items() if math.hypot(dx - bdx, dy - bdy) >= 0.6 * s), default=0.0)
    ratio = second / max(1e-9, bj)
    ok = ratio < 0.9
    hot_all += nh; hot_ok += nh if ok else 0
    rows.append((fr, {'best': [bdx, bdy], 'jacc': round(bj, 3), 'second_ratio': round(ratio, 3), 'n_ir': len(IR), 'n_hot': nh, 'eo_short': round(s, 1)}))
good = [r for r in rows if r[1] is not None]
print('影格', len(rows), '｜有框可比', len(good), '｜沒有歧義（第二高峰 <0.9×最佳）', sum(r[1]['second_ratio'] < 0.9 for r in good))
print('熱點旗標落在沒有歧義影格的比例 %.3f（%d／%d）' % (hot_ok / max(1, hot_all), hot_ok, hot_all))
rr = sorted(r[1]['second_ratio'] for r in good); jj = sorted(r[1]['jacc'] for r in good)
print('第二高峰／最佳 p10／p50／p90', rr[len(rr) // 10], rr[len(rr) // 2], rr[9 * len(rr) // 10], '｜最佳 Jaccard p10／p50／p90', jj[len(jj) // 10], jj[len(jj) // 2], jj[9 * len(jj) // 10])
print('判定：', '過' if hot_ok / max(1, hot_all) >= 0.8 else '不過 → #118 關掉')
json.dump(rows, open(pathlib.Path(os.environ['AICUP_WORK']) / 'v20/hn_r1' / 'ir_eo_bidir.json', 'w'))
