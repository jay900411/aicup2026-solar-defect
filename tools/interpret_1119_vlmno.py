"""11/19 量測上傳 v19_vlmno80（從 v17_geoEO 拿掉段 0 尾端 VLM 8B 說否的 80 個熱點）的判讀。看結果前登記，規則寫死在這裡。

80 個＝v17_geoEO 段 0 熱點裡 B（float32）<0.01、11/16 8B 是/否問法 p_yes<0.5 的視角（tmp/v17/vlm_no_tail_positions.json）。
其中 19 個是 v10 被 VLM 否決拿掉、後來被其他加入帶加回的 128 成員。
用法：python3 -I tools/interpret_1119_vlmno.py --predict
      python3 -I tools/interpret_1119_vlmno.py --a TOTAL HOT NORMAL CRACK
判讀（docs/ops/submissions.md 2026-11-19 15:2x）：
- 組檔檢驗：裂縫分項必須正好是 0.89548（只動熱點）；F1_TEXT 必須仍是 1.0。
- h：舊換算（removed_hit_rate）再做段 0 修正（seg0_corrected_rate，80 個全在段 0），段 0 公開比例 0.55、0.62 兩個情境都算。
- 另報「扣掉 19 個 128 成員」後其餘 61 個的命中範圍：h61＝(80·h − 19·h19)/61，h19 取 0.19–0.35。
- 三段（兩個情境都落在同一段才算；跨段時取較保守的那段）：
  h≤0.25 → VLM 否決在後期加入帶也成立：保留拿掉，成為新底版；下一份量 32B 獨有說否的 82 個（再登記）。
  0.25<h≤0.33 → 保留（淨正或持平），不擴大。
  h>0.33 → 退回 v17_geoEO；VLM 否決不推廣到後期加入帶，尾端的 VLM 否決線結案。
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from spkit.public_bands import break_even, removed_hit_rate, seg0_corrected_rate, weighted_hits  # noqa: E402

G = 1215
BASE = {'total': 0.8828569, 'hot': 0.66325, 'normal': 0.93922, 'crack': 0.89548, 'pred': 1227}
N_REMOVED = 80
N128 = 19
SEG0_FRAC = 1.0
SCEN = {'段 0 公開 0.55': 0.55 / 0.45, '段 0 公開 0.62': 0.62 / 0.45}
TOL = 5e-6


def total_of(hot, normal, crack):
    return 0.3 + 0.7 * (hot + normal + crack) / 3


def predict():
    T = weighted_hits(BASE['pred'], BASE['hot'], G)
    print(f'底版 v17_geoEO：P={BASE["pred"]}、G≈{G}、T≈{T:.1f}；損益平衡 {break_even(BASE["hot"]):.3f}')
    for name, k0 in SCEN.items():
        k = 1 + (k0 - 1) * SEG0_FRAC
        for h in (0.15, 0.20, 0.25, 0.33, 0.45):
            hot_true = 2 * (T - h * N_REMOVED) / (BASE['pred'] - N_REMOVED + G)
            h_pub = k * h - (k - 1) * hot_true / 2
            hot_pub = 2 * (T - h_pub * N_REMOVED) / (BASE['pred'] - N_REMOVED + G)
            tot = total_of(hot_pub, BASE['normal'], BASE['crack'])
            print(f'  {name}｜真實 h={h:.2f}：公開熱點約 {hot_pub:.4f}、總分約 {tot:.5f}（{tot - BASE["total"]:+.5f}）')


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
    print(f'v19_vlmno80：總分 {total:.7f}（由分項重算 {total_of(hot, normal, crack):.7f}）｜熱點 {hot:.5f}｜正常 {normal:.5f}｜裂縫 {crack:.5f}')
    ok = abs(crack - BASE['crack']) <= TOL
    print(f'  組檔檢驗：裂縫 {"＝" if ok else "≠"} {BASE["crack"]} → {"通過" if ok else "不符，先查組檔再判讀"}')
    hits, h_old = removed_hit_rate(base_pred=BASE['pred'], base_score=BASE['hot'], n_removed=N_REMOVED, new_score=hot, G=G)
    hs = {name: seg0_corrected_rate(h_old, hot, seg0_frac=SEG0_FRAC, k0=k0) for name, k0 in SCEN.items()}
    print(f'  舊換算 h={h_old:.3f}（加權命中 {hits:.1f}／{N_REMOVED}）；段 0 修正：' + '、'.join(f'{n} → {v:.3f}' for n, v in hs.items()))
    for n, h in hs.items():
        lo = (N_REMOVED * h - N128 * 0.35) / (N_REMOVED - N128); hi = (N_REMOVED * h - N128 * 0.19) / (N_REMOVED - N128)
        print(f'  {n}：扣掉 19 個 128 成員後，其餘 61 個的命中約 {lo:.3f}–{hi:.3f}')
    print(f'  正常類 {normal - BASE["normal"]:+.5f}（拿掉的若多為誤報，預期上升）')

    def seg(h):
        return 0 if h <= 0.25 else (1 if h <= 0.33 else 2)
    s = max(seg(v) for v in hs.values())
    print('  判讀：' + ['h≤0.25：VLM 否決在後期加入帶也成立，保留並成為新底版；下一份量 32B 獨有說否的 82 個（再登記）',
                       '0.25<h≤0.33：保留，不擴大',
                       'h>0.33：退回 v17_geoEO；尾端的 VLM 否決線結案'][s])


if __name__ == '__main__':
    main()
