#!/usr/bin/env python3
"""11/16 上傳結果的判讀（11/15 看任何 11/16 結果前寫好；規則見 docs/ops/submissions.md 的 11/16 計畫、02:30 補登記）。

用法：python3 -I tools/interpret_1116.py --a 總分 熱點 正常 裂縫 --b 總分 熱點 正常 裂縫 [--c 總分 熱點 正常 裂縫]
  --a＝v16_a（7d17c0ef）、--b＝v16_b（9683b78a）、--c＝v16_c（cd0f2389，只在交了之後才給）。分項依序是 hotspot、solar_panel、crack。

輸出：
- v16_a 組檔檢驗：裂縫、熱點的預測和已實測的 b2c、comp99 完全相同 → 裂縫分項必須正好 0.89519、熱點 0.65878；
  正常類比 comp99（0.93450）的升幅應在 +0.00010～+0.00014（推論），並反推公開正常類真值數（約 3.37／升幅）。
- v16_b：87 個加入的命中率 h（舊換算，G＝1215）、段 0 加重的敏感度（k＝1.0～1.44），以及第 3 份交不交（h ≥0.45 交 v16_c）。
- v16_c：74 個的命中率 h_c 與判讀。
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from spkit.public_bands import added_hit_rate, break_even  # noqa: E402

G = 1215
COMP99 = {'pred': 1140, 'hot': 0.65878, 'normal': 0.93450}
B2C_CRACK = 0.89519
N_B, PRED_B = 87, 1227
N_C, PRED_C = 74, 1301
SEG0_FRAC_B = 81 / 87          # v16_b 的 87 個裡，段 0 占 81 個
K_SEG0 = 0.65 / 0.45           # 公開子集段 0 比例／平均比例（11/15 02:30 估計，推論）
NORMAL_PER_NET = 1.25e-5       # comp99：加 99 個（命中 0.553）→ 正常類 +0.00013 → 每「真熱點－誤報」淨 1 個約 +1.25e-5（粗估）
TOL = 5e-6


def total_of(hot, normal, crack):
    return 0.3 + 0.7 * (hot + normal + crack) / 3


def show(tag, s):
    t, hot, normal, crack = s
    print(f'{tag}: 總分 {t:.7f}（由分項重算 {total_of(hot, normal, crack):.7f}）｜熱點 {hot:.5f}｜正常 {normal:.5f}｜裂縫 {crack:.5f}')


def check_crack(tag, crack):
    ok = abs(crack - B2C_CRACK) <= TOL
    print(f'  {tag} 裂縫分項 {"＝" if ok else "≠"} {B2C_CRACK}：{"通過" if ok else "不符 → 組檔有錯，先查清楚再交下一份"}')
    return ok


def h_sensitivity(h_old, new_hot, seg0_frac):
    out = []
    for k0 in (1.0, 1.2, K_SEG0):
        k = 1 + (k0 - 1) * seg0_frac
        out.append((k0, (h_old + (k - 1) * new_hot / 2) / k))
    return out


def main():
    ap = argparse.ArgumentParser()
    for name in ('a', 'b', 'c'):
        ap.add_argument(f'--{name}', nargs=4, type=float, metavar=('TOTAL', 'HOT', 'NORMAL', 'CRACK'), required=name != 'c')
    args = ap.parse_args()
    a, b, c = args.a, args.b, args.c

    print('== 第 1 份 v16_a（組檔檢驗）'); show('v16_a', a)
    ok_a = check_crack('v16_a', a[3])
    ok_hot = abs(a[1] - COMP99['hot']) <= TOL
    print(f'  v16_a 熱點分項 {"＝" if ok_hot else "≠"} {COMP99["hot"]}：{"通過" if ok_hot else "不符 → 組檔有錯，先查清楚再交下一份"}')
    dn = a[2] - COMP99['normal']
    in_range = 0.00010 - TOL <= dn <= 0.00014 + TOL
    gp = f'約 {3.37 / dn:,.0f}' if dn > 0 else '無法反推（升幅不是正的）'
    print(f'  正常類比 comp99 {dn:+.5f}（推論範圍 +0.00010～+0.00014：{"符合" if in_range else "不符，推論要修"}）；公開正常類真值數 {gp}')
    print(f'  總分 {a[0]:.7f}（登記預測 0.8805–0.8807：{"符合" if 0.8805 <= a[0] <= 0.8807 + 1e-7 else "不符"}）')

    print('\n== 第 2 份 v16_b（87 個熱點：r9t 孤立 63＋7＋多數視角補齊 17）'); show('v16_b', b)
    ok_b = check_crack('v16_b', b[3])
    hits, h = added_hit_rate(base_pred=COMP99['pred'], base_score=a[1], n_added=N_B, new_score=b[1], G=G)
    print(f'  h（舊換算，G＝{G}）＝ {h:.3f}（加權命中 {hits:.1f}／{N_B}）｜損益平衡 {break_even(b[1]):.3f}（這裡沒有段 0 偏差）')
    print('  段 0 加重的敏感度（真實 h）：' + '、'.join(f'k₀={k0:.2f} → {ht:.3f}' for k0, ht in h_sensitivity(h, b[1], SEG0_FRAC_B)))
    net = (b[2] - a[2]) / NORMAL_PER_NET
    h_n = (N_B + net) / 2 / N_B
    print(f'  交叉檢查（粗估，未驗證）：正常類 {b[2] - a[2]:+.5f} → 真熱點－誤報 約 {net:+.1f} 個 → 命中率約 {h_n:.2f}')
    if h >= 0.45:
        verdict_b = '保留 v16_b；r9t 在 B 沒碰過的模組上成立 → 交第 3 份 v16_c（cd0f238998eafa4be32b5912c73c5b31）'
    elif h >= 0.33:
        verdict_b = '保留 v16_b、不往下擴大 → 不交 v16_c；第 3 份改用今天研究產出的候選（看結果前另行登記），沒有就不交'
    else:
        verdict_b = 'v16_b 不收（v16_a 為最佳）→ 不交 v16_c；r9t 只在更高門檻另議'
    print(f'  判讀：{verdict_b}')

    if c is not None:
        print('\n== 第 3 份 v16_c（74 個：B 沒碰過的 r9t 0.8–0.97，外推）'); show('v16_c', c)
        check_crack('v16_c', c[3])
        hits_c, hc = added_hit_rate(base_pred=PRED_B, base_score=b[1], n_added=N_C, new_score=c[1], G=G)
        print(f'  h_c（舊換算）＝ {hc:.3f}（加權命中 {hits_c:.1f}／{N_C}）｜損益平衡 {break_even(c[1]):.3f}')
        print('  段 0 加重的敏感度（真實 h_c）：' + '、'.join(f'k₀={k0:.2f} → {ht:.3f}' for k0, ht in h_sensitivity(hc, c[1], 1.0)))
        if hc >= 0.45:
            print('  判讀：r9t 的校準延伸到 0.8 → 下一步量 0.6–0.8（再 67 個），並用共同訓練擴大')
        elif hc >= 0.33:
            print('  判讀：保留，但不再往下')
        else:
            print('  判讀：不收；r9t 只用 ≥0.968')

    print('\n== 檢驗摘要：', '組檔檢驗通過' if (ok_a and ok_hot and ok_b) else '組檔檢驗沒過，先停下來查')


if __name__ == '__main__':
    main()
