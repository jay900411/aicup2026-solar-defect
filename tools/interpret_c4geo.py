"""11/17 第 1 份 v17_c4geo（v16_b＋EO 框幾何＋C4 否決 47 個熱點）的判讀。看結果前登記，規則寫死在這裡。

用法：python3 -I tools/interpret_c4geo.py --r TOTAL HOT NORMAL CRACK    （v17_c4geo 的公開分數）
      python3 -I tools/interpret_c4geo.py --predict                      （印登記用的預期分數）

判讀（docs/ops/submissions.md 2026-11-17 第 1 份）：
- 熱點只受 C4 影響（框幾何沒動 IR）：舊換算 removed_hit_rate，再做段 0 修正（45／47）得 h。
  h<0.25 → C4 保留、第 3 份可量非 v5c 8B 0.2–0.5；0.25≤h<0.33 → 保留、不擴大；h≥0.33 → 退回 C4。
  用 h 拆 v17_a：rz 那 111 個的命中＝(62.7−47h)/111。
- 框幾何：正常類的變化扣掉 C4 的約 +0.0001 後，≥+0.002 且裂縫沒有降超過 0.003 → 轉移成立、保留；≤0 → 退回；中間 → 保留、低優先。
- 第 2 份底版：兩者都保留 → v17_c4geo；只退 C4 → v17_geoEO；只退框幾何 → v16_b＋C4；都退 → v16_b。
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from spkit.public_bands import break_even, removed_hit_rate, seg0_corrected_rate, weighted_hits  # noqa: E402

G = 1215
BASE = {'total': 0.8816848, 'hot': 0.66325, 'normal': 0.93448, 'crack': 0.89519, 'pred': 1227}
N_REMOVED = 47
SEG0_FRAC = 45 / 47
K0 = 0.65 / 0.45
C4_NORMAL_EFFECT = 0.0001
V17A_WEIGHTED_HITS, V17A_RZ_N = 62.7, 111


def total_of(hot, normal, crack):
    return 0.3 + 0.7 * (hot + normal + crack) / 3


def predict():
    T = weighted_hits(BASE['pred'], BASE['hot'], G)
    print(f'底版 v16_b：P={BASE["pred"]}、G≈{G}、T≈{T:.1f}；損益平衡 {break_even(BASE["hot"]):.3f}')
    for h in (0.19, 0.25, 0.30, 0.33, 0.38):
        hot = 2 * (T - h * N_REMOVED) / (BASE['pred'] - N_REMOVED + G)
        print(f'  C4 命中 h={h:.2f}（舊換算的量級）：熱點 {hot:.5f}（{hot - BASE["hot"]:+.5f}）')
    print('  框幾何（推論）：正常類 +0.002～+0.005、裂縫 0～+0.007、熱點不受影響')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--r', nargs=4, type=float, metavar=('TOTAL', 'HOT', 'NORMAL', 'CRACK'))
    ap.add_argument('--predict', action='store_true')
    a = ap.parse_args()
    if a.predict or not a.r:
        predict()
        if not a.r:
            return
    total, hot, normal, crack = a.r
    print(f'v17_c4geo：總分 {total:.7f}（由分項重算 {total_of(hot, normal, crack):.7f}）｜熱點 {hot:.5f}｜正常 {normal:.5f}｜裂縫 {crack:.5f}')
    hits, h_old = removed_hit_rate(base_pred=BASE['pred'], base_score=BASE['hot'], n_removed=N_REMOVED, new_score=hot, G=G)
    h = seg0_corrected_rate(h_old, hot, seg0_frac=SEG0_FRAC, k0=K0)
    keep_c4 = h < 0.33
    print(f'  C4：舊換算 h={h_old:.3f}（加權命中 {hits:.1f}／{N_REMOVED}）→ 段 0 修正後 h={h:.3f} → '
          + ('保留，第 3 份可量 8B 0.2–0.5' if h < 0.25 else ('保留、不擴大' if keep_c4 else '退回 C4')))
    print(f'  拆 v17_a：rz 那 111 個的加權命中≈{(V17A_WEIGHTED_HITS - hits) / V17A_RZ_N:.3f}（舊換算口徑）')
    d_norm = normal - BASE['normal'] - C4_NORMAL_EFFECT; d_crack = crack - BASE['crack']
    if d_norm >= 0.002 and d_crack >= -0.003:
        geo = '轉移成立、保留'; keep_geo = True
    elif d_norm <= 0 or d_crack < -0.003:
        geo = '退回框幾何'; keep_geo = False
    else:
        geo = '保留、框幾何線低優先'; keep_geo = True
    print(f'  框幾何：正常類 {normal - BASE["normal"]:+.5f}（扣 C4 後 {d_norm:+.5f}）、裂縫 {d_crack:+.5f} → {geo}')
    base2 = {(True, True): 'v17_c4geo', (False, True): 'v17_geoEO', (True, False): 'v16_b＋C4（重組）', (False, False): 'v16_b'}[(keep_c4, keep_geo)]
    print(f'  第 2 份底版：{base2}')


if __name__ == '__main__':
    main()
