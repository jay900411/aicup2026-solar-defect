# 本機：78 號圖上下兩區用同一個左右分法分型，
# 並重算右緣直立亮帶 26 個的不確定度（H_R＝H_D−H_L 是同一批公開影像上的差，兩次量測裡左緣 37 個的部分會抵銷；主要的不確定來自「這 26 個在公開裡有幾個」）。
import json, math, pathlib, random
J = pathlib.Path(__file__).resolve().parent
E = json.loads((J / 'flag_elong.json').read_text()); es = json.loads((J / 'elong_sets.json').read_text())
tab = json.loads((J / 'feat_table.json').read_text())
side = lambda k: 'L' if (E[k][1][0] + E[k][1][2]) / 2 < 26.7 else ('R' if (E[k][1][0] + E[k][1][2]) / 2 >= 53.3 else 'M')  # noqa: E731
for name in ('low12', 'top12'):
    ks = es[name]
    print(name, [(k, side(k), tab[k]['grp']) for k in ks])
    print('   左', sum(side(k) == 'L' for k in ks), '右', sum(side(k) == 'R' for k in ks), '中', sum(side(k) == 'M' for k in ks))
# 不確定度：26 個分在幾張影格；公開／私有是依影格切，模擬「每張影格以機率 f0 進公開」時，公開裡的個數和 f0×26 差多少
S = json.loads((J / 'v34k_sets.json').read_text()); R26, L37 = S['right26'], S['left37']
for name, ks in (('右緣 26', R26), ('左緣 37', L37)):
    fr = {}
    for k in ks:
        fr[k.split('|')[0]] = fr.get(k.split('|')[0], 0) + 1
    print(name, '個數', len(ks), '影格數', len(fr), '每張影格個數', sorted(fr.values(), reverse=True)[:8])
    for f0 in (0.55, 0.62):
        rng = random.Random(1); ratios = []
        for _ in range(20000):
            m = sum(c for c in fr.values() if rng.random() < f0)
            ratios.append(m / (f0 * len(ks)))
        ratios.sort()
        print('   f0=%.2f：公開個數 ÷ (f0×n) 的 5%%／50%%／95%% 分位 %.2f／%.2f／%.2f' % (f0, ratios[1000], ratios[10000], ratios[19000]))
for f0, hr, hk in ((0.55, 0.972, 0.292), (0.62, 0.903, 0.300)):
    # 推算的 hr＝公開命中數 ÷ (f0×26)；公開個數若是 r×f0×26，真正的公開命中率＝hr÷r。二項標準誤用公開約 f0×26 個
    print('f0=%.2f：右緣推算 %.2f；若公開個數多 20%%（r=1.2）→ %.2f；少 20%%（r=0.8）→ %.2f；二項標準誤 %.3f' % (f0, hr, hr / 1.2, min(1.0, hr / 0.8), math.sqrt(max(hr * (1 - hr), 0.03) / (f0 * 26))))
