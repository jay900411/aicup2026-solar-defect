"""11/19 量測上傳 v19_ctxweak209（從 v16_b 拿掉「弱脈絡格」209 個熱點）的判讀。

狀態：11/19 11:20 撤回、沒有上傳（這格一半沒入群，有實測支持的子型已量過 0.53–0.55；見 experiments.md 11:20）。
保留當之後拿掉量測的判讀範本；重用時改 N_REMOVED、SEG0_FRAC 和下面的登記時間。

弱脈絡格：v16_b 段 0 熱點裡，所在實體（r08 群集）的 v16_b 熱點視角 ≤2、所在影格的 v16_b 熱點 ≥6、B（float32）<0.5。
用法：python3 -I tools/interpret_1119_ctx.py --predict
      python3 -I tools/interpret_1119_ctx.py --a TOTAL HOT NORMAL CRACK
判讀（11/19 11:1x 草擬，未登記生效）：
- 組檔檢驗：裂縫分項必須正好是 0.89519，F1_TEXT 必須仍是 1.0（以平台回傳的結果確認）。
- 命中率 h：舊換算（removed_hit_rate）再做段 0 修正（seg0_corrected_rate，209 個全在段 0），段 0 公開比例 0.55、0.62 兩個情境都算。
- 三段（兩個情境都落在同一段才算；跨段時取較保守的那段）：
  h≤0.25 → 脈絡反面成立：保留拿掉，成為新底版；下一份細化（各自再登記）。
  0.25<h≤0.33 → 保留拿掉（淨正或持平），不擴大。
  h>0.33 → 退回 v16_b；記錄「批次 #2 的脈絡效應只有保護作用，反面沒有可用的誤報集中」，四次聯立的先驗（−0.27）不成立。
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from spkit.public_bands import break_even, removed_hit_rate, seg0_corrected_rate, weighted_hits  # noqa: E402

G = 1215
BASE = {'total': 0.8816848, 'hot': 0.66325, 'normal': 0.93448, 'crack': 0.89519, 'pred': 1227}
N_REMOVED = 209
SEG0_FRAC = 1.0
SCEN = {'段 0 公開 0.55': 0.55 / 0.45, '段 0 公開 0.62': 0.62 / 0.45}
TOL = 5e-6


def total_of(hot, normal, crack):
    return 0.3 + 0.7 * (hot + normal + crack) / 3


def predict():
    T = weighted_hits(BASE['pred'], BASE['hot'], G)
    print(f'底版 v16_b：P={BASE["pred"]}、G≈{G}、T≈{T:.1f}；損益平衡 {break_even(BASE["hot"]):.3f}')
    for name, k0 in SCEN.items():
        k = 1 + (k0 - 1) * SEG0_FRAC
        for h in (0.17, 0.25, 0.33, 0.44):
            hot_true = 2 * (T - h * N_REMOVED) / (BASE['pred'] - N_REMOVED + G)
            h_pub = k * h - (k - 1) * hot_true / 2
            hot_pub = 2 * (T - h_pub * N_REMOVED) / (BASE['pred'] - N_REMOVED + G)
            print(f'  {name}｜真實 h={h:.2f}：公開熱點約 {hot_pub:.4f}、總分約 {total_of(hot_pub, BASE["normal"], BASE["crack"]):.5f}'
                  f'（{total_of(hot_pub, BASE["normal"], BASE["crack"]) - BASE["total"]:+.5f}）')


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
    print(f'v19_ctxweak209：總分 {total:.7f}（由分項重算 {total_of(hot, normal, crack):.7f}）｜熱點 {hot:.5f}｜正常 {normal:.5f}｜裂縫 {crack:.5f}')
    ok = abs(crack - BASE['crack']) <= TOL
    print(f'  組檔檢驗：裂縫 {"＝" if ok else "≠"} {BASE["crack"]} → {"通過" if ok else "不符，先查組檔再判讀"}')
    hits, h_old = removed_hit_rate(base_pred=BASE['pred'], base_score=BASE['hot'], n_removed=N_REMOVED, new_score=hot, G=G)
    hs = {name: seg0_corrected_rate(h_old, hot, seg0_frac=SEG0_FRAC, k0=k0) for name, k0 in SCEN.items()}
    print(f'  舊換算 h={h_old:.3f}（加權命中 {hits:.1f}／{N_REMOVED}）；段 0 修正：' + '、'.join(f'{n} → {v:.3f}' for n, v in hs.items()))
    print(f'  正常類 {normal - BASE["normal"]:+.5f}（拿掉的若多為誤報，預期上升）')

    def seg(h):
        return 0 if h <= 0.25 else (1 if h <= 0.33 else 2)
    s = max(seg(v) for v in hs.values())
    print('  判讀：' + ['h≤0.25：脈絡反面成立，保留並成為新底版；下一份細化（再登記）',
                       '0.25<h≤0.33：保留，不擴大',
                       'h>0.33：退回 v16_b；脈絡效應只有保護作用、四次聯立先驗不成立'][s])


if __name__ == '__main__':
    main()
