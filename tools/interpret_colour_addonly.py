"""偽彩色只新增候選（底版 v49b）的通用判讀：同 interpret_v50a.py 的換算與規則，加入個數由環境變數 ADD_SEG0、ADD_OTHER 給（看結果前登記時寫死在登記裡）。
  ADD_SEG0=… ADD_OTHER=… python3 -I tools/interpret_colour_addonly.py --predict
  ADD_SEG0=… ADD_OTHER=… python3 -I tools/interpret_colour_addonly.py --a TOTAL HOT NORMAL CRACK TEXT
判讀（與 v50a 相同）：組檔檢驗（裂縫 0.92636、F1_TEXT 1.0）；A、B 兩情境 h 都 ≥ 0.47 → 改用新檔當最終檔；都 < 0.369 → 維持 v49b；其他 → 判定不了、維持 v49b。
原 v50a 說明如下。
v50a（v49b ＋ 偽彩色 VLM 找到的整片新板 57 個：段 0 39、其他偽彩色航段 18）的判讀。看結果前登記，規則寫死在這裡。

換算沿用 v48a／interpret_1119_reshoot.py 的同一套（redo71 式；只用熱點分項，底版 v49b）：
  P＝f0·N段0＋0.40·N其他偽彩色＋fg·N灰階（v49b 熱點數 782／135／101）、G＝1225·fg、Tw＝熱點·(P+G)/2；
  加入的公開數 m＝f0·39＋0.40·18；h＝(熱點'·(P+m+G)/2 − Tw)/(0.94·m)；損益平衡 h＊＝熱點/(2·0.94)≈0.369。
  情境 A：f0 0.55、fg 0.37；情境 B：f0 0.62、fg 0.32。
判讀：
- 組檔檢驗：裂縫必須正好 0.92636、F1_TEXT 1.0；不符 → 判定不了，最終檔維持 v49b。
- A、B 的 h 都 ≥ 0.47 → 改用 v50a 當最終檔。
- A、B 的 h 都 < 0.369 → 維持 v49b；這個模型（灰階原尺度訓練、沒做偽彩色來回與段 0 尺度）以「是 > 否」
  挑偽彩色新板沒有可用的判斷力，同一規則的其餘兩群（那些板子的別張 53、以前標過的 108）不再上傳；偽彩色方向要換訓練方式才重開。
- 解析度：約 29～31 個公開視角、約 48 片板，h 的標準誤約 0.09～0.1；0.369 對 0.47 只差約一個標準誤，「判定不了」很可能。
- 其他（含 h 落在 0～1 之外）→ 判定不了，維持 v49b。
用法：python3 -I tools/interpret_v50a.py --predict
      python3 -I tools/interpret_v50a.py --a TOTAL HOT NORMAL CRACK TEXT
"""
import argparse
import os

BASE = {'total': 0.8982627, 'hot': 0.69439, 'normal': 0.94322, 'crack': 0.92636}
N = {'seg0': 782, 'other': 135, 'gray': 101}
ADD = {"seg0": int(os.environ.get("ADD_SEG0", "0")), "other": int(os.environ.get("ADD_OTHER", "0"))}
SCEN = {'A（f0 0.55、fg 0.37）': (0.55, 0.37), 'B（f0 0.62、fg 0.32）': (0.62, 0.32)}
ADOPT, BREAK_EVEN, TOL = 0.47, BASE['hot']/(2*0.94), 5e-6


def total_of(hot, normal, crack, text=1.0):
    return 0.7*(hot+normal+crack)/3 + 0.3*text


def setup(f0, fg):
    P = f0*N['seg0'] + 0.40*N['other'] + fg*N['gray']; G = 1225*fg
    return P, G, BASE['hot']*(P+G)/2, f0*ADD['seg0'] + 0.40*ADD['other']


def hot_after(h, f0, fg):
    P, G, Tw, m = setup(f0, fg); return 2*(Tw + 0.94*h*m)/(P+m+G)


def h_from(hot, f0, fg):
    P, G, Tw, m = setup(f0, fg); return (hot*(P+m+G)/2 - Tw)/(0.94*m)


def verdict(hot, crack, text):
    if abs(crack-BASE['crack']) > TOL or abs(text-1.0) > TOL: return '組檔檢驗不過：判定不了，最終檔維持 v49b'
    hs = [h_from(hot, f0, fg) for f0, fg in SCEN.values()]
    if any(not 0 <= h <= 1 for h in hs): return '換算出 0～1 以外：判定不了，最終檔維持 v49b'
    if all(h >= ADOPT for h in hs): return '兩情境 h 都 ≥ 0.47：改用這份當最終檔'
    if all(h < BREAK_EVEN for h in hs): return '兩情境 h 都 < 0.369：維持 v49b；這個模型以「是 > 否」挑偽彩色新板沒有可用的判斷力'
    return '介於中間：判定不了，最終檔維持 v49b'


def predict():
    print(f'損益平衡 h＊≈{BREAK_EVEN:.3f}')
    for name, (f0, fg) in SCEN.items():
        print(f'{name}：加入的公開視角約 {setup(f0, fg)[3]:.1f} 個')
        for h in (0.0, 0.1, 0.2, BREAK_EVEN, 0.5, 0.65):
            hot = hot_after(h, f0, fg); tot = total_of(hot, BASE['normal'], BASE['crack'])
            print(f'   h={h:.3f}：熱點 {hot:.5f}（{hot-BASE["hot"]:+.5f}）、總分約 {tot:.5f}（{tot-BASE["total"]:+.5f}；正常類另計）')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--a', nargs=5, type=float, metavar=('TOTAL', 'HOT', 'NORMAL', 'CRACK', 'TEXT'))
    ap.add_argument('--predict', action='store_true'); a = ap.parse_args()
    if a.predict or not a.a: predict()
    if not a.a: return
    total, hot, normal, crack, text = a.a
    print(f'候選：總分 {total:.7f}（分項重算 {total_of(hot, normal, crack, text):.7f}）｜熱點 {hot:.5f}（{hot-BASE["hot"]:+.5f}）｜正常 {normal:.5f}（{normal-BASE["normal"]:+.5f}）')
    print('  h：' + '、'.join(f'{n} {h_from(hot, f0, fg):.3f}' for n, (f0, fg) in SCEN.items()))
    print('  判讀：' + verdict(hot, crack, text))


if __name__ == '__main__': main()
