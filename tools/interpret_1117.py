"""11/17 第 1 份 v17_a（從 v16_b 否決 158 個熱點）的判讀。看結果前登記，規則寫死在這裡。

用法：python3 -I tools/interpret_1117.py --a TOTAL HOT NORMAL CRACK        （v17_a 的公開分數）
      python3 -I tools/interpret_1117.py --predict                          （印登記用的預期分數）

判讀（docs/ops/submissions.md 2026-11-17）：
- 組檔檢驗：裂縫分項必須正好是 0.89519（只動熱點），F1_TEXT 必須仍是 1.0（另以平台回傳的結果確認）。
- 被拿掉那批的命中率：先用舊換算（public_bands.removed_hit_rate），再做段 0 偏差修正（seg0_corrected_rate，段 0 占 136／158）。
- 三段決定（用修正後的 h）：≤0.19 → 下一份擴大到 rz 4–5（仍不動 c05、不動破裂類成因句）；0.19–0.33 → 保留 v17_a、不擴大；>0.33 → 下一份撤回、回到 v16_b。
  （11/16 08:38 修訂、看結果前：原本 ≤0.25 就擴大到 rz<5。分段上界 rz 4–5 是 0.40–0.48，高於 rz<4 的 0.33–0.35；以 v17_a 實測對上界的比例推 4–5，要 ≤0.25 才擴大。）
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from spkit.public_bands import break_even, removed_hit_rate, seg0_corrected_rate, weighted_hits  # noqa: E402

G = 1215
BASE = {'total': 0.8816848, 'hot': 0.66325, 'normal': 0.93448, 'crack': 0.89519, 'pred': 1227}
N_REMOVED = 158
SEG0_FRAC = 136 / 158
K0 = 0.65 / 0.45
TOL = 5e-6


def total_of(hot, normal, crack):
    return 0.3 + 0.7 * (hot + normal + crack) / 3


def predict():
    T = weighted_hits(BASE['pred'], BASE['hot'], G)
    k = 1 + (K0 - 1) * SEG0_FRAC
    print(f'底版 v16_b：P={BASE["pred"]}、G≈{G}、T≈{T:.1f}；損益平衡 {break_even(BASE["hot"]):.3f}；段 0 占 {SEG0_FRAC:.3f}、k={k:.3f}')
    for h in (0.10, 0.20, 0.25, 0.33):
        hot_true = 2 * (T - h * N_REMOVED) / (BASE['pred'] - N_REMOVED + G)
        h_pub = k * h - (k - 1) * hot_true / 2           # 公開子集看到的（舊換算會得到的）命中率
        hot_pub = 2 * (T - h_pub * N_REMOVED) / (BASE['pred'] - N_REMOVED + G)
        print(f'  真實 h={h:.2f}：全測試熱點 {hot_true:.4f}（總分 {total_of(hot_true, BASE["normal"], BASE["crack"]) - BASE["total"] + BASE["total"]:.5f} 量級）'
              f'｜公開預期熱點 {hot_pub:.4f}、總分約 {total_of(hot_pub, BASE["normal"], BASE["crack"]):.5f}（{total_of(hot_pub, BASE["normal"], BASE["crack"]) - BASE["total"]:+.5f}）')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', nargs=4, type=float, metavar=('TOTAL', 'HOT', 'NORMAL', 'CRACK'))
    ap.add_argument('--predict', action='store_true')
    a = ap.parse_args()
    if a.predict or not a.a:
        predict()
        if not a.a:
            return
    total, hot, normal, crack = a.a
    print(f'v17_a：總分 {total:.7f}（由分項重算 {total_of(hot, normal, crack):.7f}）｜熱點 {hot:.5f}｜正常 {normal:.5f}｜裂縫 {crack:.5f}')
    ok = abs(crack - BASE['crack']) <= TOL
    print(f'  組檔檢驗：裂縫 {"＝" if ok else "≠"} {BASE["crack"]} → {"通過" if ok else "不符，先查組檔再判讀"}')
    hits, h_old = removed_hit_rate(base_pred=BASE['pred'], base_score=BASE['hot'], n_removed=N_REMOVED, new_score=hot, G=G)
    h = seg0_corrected_rate(h_old, hot, seg0_frac=SEG0_FRAC, k0=K0)
    print(f'  被拿掉那批：舊換算 h={h_old:.3f}（加權命中 {hits:.1f}／{N_REMOVED}）→ 段 0 修正後 h={h:.3f}')
    print(f'  正常類 {normal - BASE["normal"]:+.5f}（拿掉的若多為誤報，預期小幅上升）')
    print(f'  推估 rz 4–5 那段的命中（實測 h÷上界 0.34 × 4–5 上界 0.44）：{h / 0.34 * 0.44:.3f}')
    if h <= 0.19:
        print('  決定：h≤0.19 → 保留 v17_a；下一份擴大到 rz 4–5（仍不動 c05、不動破裂類成因句）。')
    elif h <= 0.33:
        print('  決定：0.19<h≤0.33 → 保留 v17_a，不擴大。')
    else:
        print('  決定：h>0.33 → 下一份撤回，回到 v16_b；rz 在個體層級不當否決。')


if __name__ == '__main__':
    main()
