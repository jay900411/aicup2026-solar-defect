"""上傳一（v49b＋測試 1 熱點 259 個＋裂縫 A9d 加入 C 個）的判讀；規則見 docs/ops/submissions.md 12/04「上傳一」登記（看結果前）。
  python3 -I tools/interpret_upload1.py --c C --a TOTAL HOT NORMAL CRACK TEXT
- 熱點這半：同 interpret_colour_addonly.py 的換算（ADD_SEG0=234、ADD_OTHER=25；A：f0 0.55、fg 0.37；B：0.62／0.32）。
  兩情境 h 都 ≥ 0.47 → 併入；都 < 0.369 → 不併入；其他（含 0～1 以外）→ 判定不了、不併入。另報 239 那群的命中區間。
- 裂縫這半：官方 F1＝2RP/(R+P)（kit_metric.py），底版 0.92636。C＝0 時裂縫必須不變。
  否則把裂縫分項拆成公開命中 n_TP、誤報 n_FP 的整數解（Σs 20.2～21.2；命中的 r、s 0.85～0.95；公開預測數 n 21～25、真值 G 21～24，
  並滿足 G/Σr＋n/Σs＝2/0.92636）。唯一解且 n_TP≥1、n_TP/(n_TP+n_FP)≥0.5 → 併入；其他 → 不併入。
- 文字必須 1.0。
"""
import argparse
import itertools
import os
import sys
from pathlib import Path

os.environ['ADD_SEG0'], os.environ['ADD_OTHER'] = '234', '25'
sys.path.insert(0, str(Path(__file__).resolve().parent))
import interpret_colour_addonly as ia  # noqa: E402

CRACK0, TOL = 0.92636, 5e-6
M20 = {'A（f0 0.55、fg 0.37）': 0.55*16 + 0.40*4, 'B（f0 0.62、fg 0.32）': 0.62*16 + 0.40*4}


def crack_pred(n_tp, n_fp, Ss, r, n, G):
    inv = 2/CRACK0; nS = n/Ss; GR = inv - nS
    if GR <= 0: return None
    Sr = G/GR
    return 2/(G/(Sr + n_tp*r) + (n + n_tp + n_fp)/(Ss + n_tp*r))


def crack_solutions(obs, C):
    sols = []
    for n_tp in range(0, min(C, 3) + 1):
        for n_fp in range(0, C - n_tp + 1):
            vals = [v for Ss, r, n, G in itertools.product((20.2, 20.7, 21.2), (0.85, 0.9, 0.95), (21, 23, 25), (21, 22, 24))
                    if (v := crack_pred(n_tp, n_fp, Ss, r, n, G)) is not None]
            lo, hi = min(vals), max(vals)
            if lo - 3e-4 <= obs <= hi + 3e-4: sols.append((n_tp, n_fp, round(lo, 5), round(hi, 5)))
    return sols


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--c', type=int, required=True, help='裂縫加入個數（組檔時寫死）'); ap.add_argument('--a', type=float, nargs=5, metavar=('TOTAL', 'HOT', 'NORMAL', 'CRACK', 'TEXT'), required=True)
    a = ap.parse_args(); total, hot, normal, crack, text = a.a
    calc = ia.total_of(hot, normal, crack, text); print(f'總分核對：分項換算 {calc:.7f}，平台 {total:.7f}，差 {calc - total:+.7f}')
    if abs(text - 1.0) > TOL: print('文字不是 1.0：組檔有問題，兩半都判定不了，最終檔維持 v49b'); return
    print('熱點這半：')
    hs = []
    for name, (f0, fg) in ia.SCEN.items():
        h = ia.h_from(hot, f0, fg); hs.append(h); P, G, Tw, m = ia.setup(f0, fg); m20 = M20[name]; m239 = m - m20
        print(f'  {name}：h＝{h:.3f}（加入的公開視角約 {m:.1f}）；239 那群 {max(0., (h*m - m20)/m239):.3f}～{min(1., h*m/m239):.3f}（20 那群 0～1 都相容）')
    if any(not 0 <= h <= 1 for h in hs): hv = '換算出 0～1 以外：判定不了，不併入'
    elif all(h >= ia.ADOPT for h in hs): hv = '兩情境 h 都 ≥ 0.47：熱點這半併入最終檔'
    elif all(h < ia.BREAK_EVEN for h in hs): hv = '兩情境 h 都 < 0.369：熱點這半不併入（這個模型以「是 > 否」在偽彩色挑，沒有可用的判斷力）'
    else: hv = '介於中間：判定不了，不併入'
    print('  →', hv)
    print('裂縫這半：')
    if a.c == 0:
        print('  沒有加入裂縫；', '裂縫不變，組檔正確' if abs(crack - CRACK0) <= TOL else f'裂縫變了（{crack}）：組檔有問題')
        return
    sols = crack_solutions(crack, a.c)
    for s in sols: print(f'  相容的整數解：公開命中 {s[0]}、公開誤報 {s[1]}（模型範圍 {s[2]}～{s[3]}）')
    if len(sols) != 1: print('  → 拆不出唯一整數解：不併入'); return
    n_tp, n_fp = sols[0][:2]
    ok = n_tp >= 1 and n_tp/(n_tp + n_fp) >= 0.5
    print('  →', '併入最終檔' if ok else ('沒有任何加入落在公開：量不到，不併入' if n_tp + n_fp == 0 else '不併入'))


if __name__ == '__main__':
    main()
