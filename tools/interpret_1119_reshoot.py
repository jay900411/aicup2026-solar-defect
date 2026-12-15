"""11/19 量測上傳 v19_reshoot35（在 v17_geoEO 加回 35 個「重拍的已知熱模組」視角）的判讀。看結果前登記，規則寫死在這裡。

35 個＝灰階航段裡，對某個訓練熱點航次（G01–G04）熱點切片的最近鄰相關超過該航次虛無 max、為影格第一名且領先 ≥0.05、
B（float32）≥0.5、現行標成正常的 IR 視角（tmp/v17/reshoot_objects.py）。全部都是 11/11 拿掉灰階 93 個時一起被拿掉的。
航段：段 3 26、段 9 3、段 1／14／53／100／119／136 各 1。成因句沿用 v11_drop10crack 同位置原句。
用法：python3 -I tools/interpret_1119_reshoot.py --predict
      python3 -I tools/interpret_1119_reshoot.py --a TOTAL HOT NORMAL CRACK TEXT
換算（redo71 式，同 tmp/v17/recompute/recompute_rates.py）：
  P＝f0·N段0＋0.40·N其他偽彩色＋fg·N灰階（底版熱點數）、G＝1225·fg、Tw＝F1·(P+G)/2；加入 m＝fa·35 個；h＝(F1'(P+m+G)/2 − Tw)/(0.94·m)。
  情境 A：f0＝0.55、fg＝0.37、fa＝fg；情境 B：f0＝0.62、fg＝0.32、fa＝fg；敏感度 C：同 A 但 fa＝0.20（段 3 偏私有）。
判讀：
- 組檔檢驗：裂縫必須正好 0.89548；F1_TEXT 必須仍是 1.0（否則退回：成因句出問題）。
- A、B 兩情境的 h 都 ≥0.33 → 保留，成為新底版。
- A、B 兩情境的 h 都 <0.20 → 退回 v17_geoEO；記錄「樣板＋B 有把握在灰階挑不出被標的視角，11/11 的 0.19 成立」。
- 其他 → 保留但標「不確定」（公開裡只有約 10 個，標準誤約 0.15；主要收益在私有集），留給私有榜開放期確認。
"""
import argparse

BASE = {'total': 0.8828569, 'hot': 0.66325, 'normal': 0.93922, 'crack': 0.89548}
N = {'seg0': 1071, 'other': 135, 'gray': 21}
N_ADD = 35
SCEN = {'A（f0 0.55、fg 0.37）': (0.55, 0.37, 0.37), 'B（f0 0.62、fg 0.32）': (0.62, 0.32, 0.32), 'C（同 A、加入那批公開 0.20）': (0.55, 0.37, 0.20)}
TOL = 5e-6


def total_of(hot, normal, crack, text=1.0):
    return 0.7 * (hot + normal + crack) / 3 + 0.3 * text


def setup(f0, fg, fa):
    P = f0 * N['seg0'] + 0.40 * N['other'] + fg * N['gray']; G = 1225 * fg
    return P, G, BASE['hot'] * (P + G) / 2, fa * N_ADD


def predict():
    for name, (f0, fg, fa) in SCEN.items():
        P, G, Tw, m = setup(f0, fg, fa)
        print(f'{name}：公開熱點預測約 {P:.0f}、真值約 {G:.0f}、加入的公開數約 {m:.1f}')
        for h in (0.19, 0.33, 0.6, 0.85):
            hot = 2 * (Tw + 0.94 * h * m) / (P + m + G)
            print(f'   h={h:.2f}：熱點約 {hot:.5f}（{hot - BASE["hot"]:+.5f}）、總分約 {total_of(hot, BASE["normal"], BASE["crack"]):.5f}'
                  f'（{total_of(hot, BASE["normal"], BASE["crack"]) - BASE["total"]:+.5f}）')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', nargs=5, type=float, metavar=('TOTAL', 'HOT', 'NORMAL', 'CRACK', 'TEXT'))
    ap.add_argument('--predict', action='store_true')
    a = ap.parse_args()
    if a.predict or not a.a:
        predict()
        if not a.a:
            return
    total, hot, normal, crack, text = a.a
    print(f'v19_reshoot35：總分 {total:.7f}（由分項重算 {total_of(hot, normal, crack, text):.7f}）｜熱點 {hot:.5f}｜正常 {normal:.5f}｜裂縫 {crack:.5f}｜文字 {text}')
    ok = abs(crack - BASE['crack']) <= TOL and abs(text - 1.0) <= TOL
    print(f'  組檔檢驗：裂縫 {"＝" if abs(crack - BASE["crack"]) <= TOL else "≠"} {BASE["crack"]}、文字 {"＝" if abs(text - 1.0) <= TOL else "≠"} 1.0 → {"通過" if ok else "不符，退回並查成因句"}')
    hs = {}
    for name, (f0, fg, fa) in SCEN.items():
        P, G, Tw, m = setup(f0, fg, fa)
        hs[name] = (hot * (P + m + G) / 2 - Tw) / (0.94 * m)
    print('  加入那批的命中 h：' + '、'.join(f'{n} {v:.3f}' for n, v in hs.items()))
    print(f'  正常類 {normal - BASE["normal"]:+.5f}（加入的若是真熱點，正常類少了誤報框，應略升）')
    hA, hB = hs['A（f0 0.55、fg 0.37）'], hs['B（f0 0.62、fg 0.32）']
    if not ok:
        verdict = '組檔檢驗不過：退回 v17_geoEO，先查成因句'
    elif hA >= 0.33 and hB >= 0.33:
        verdict = 'A、B 都 ≥0.33：保留，成為新底版'
    elif hA < 0.20 and hB < 0.20:
        verdict = 'A、B 都 <0.20：退回 v17_geoEO；11/11 的 0.19 成立，重拍樣板＋B 在灰階挑不出被標的視角'
    else:
        verdict = '介於中間：保留但標不確定，留給私有榜開放期確認'
    print('  判讀：' + verdict)


if __name__ == '__main__':
    main()
