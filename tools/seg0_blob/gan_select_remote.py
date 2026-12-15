# 經 stdin 送到 5090（只讀）：產生器網格的挑選——照 docs/spec/gan-refiner-seg0.md「產生器的評估與挑選」（12/01 看結果前寫定）。
# 內容關卡：熱斑對比保留中位數 ≥0.5、熱斑最亮點位移中位數 ≤3 px、負例對比放大中位數 ≤1.5、黑像素不變；
# 全過的設定中取真偽 AUC 最低者，AUC 差 <0.02 時看 KID。印出各組指標與挑選結果。
import json, pathlib, sys
A = pathlib.Path(sys.executable).parents[2] / 'runs' / 'synth_keep' / 'aicup_synth' / 'gan2f'
rows = []
for d in sorted(p for p in A.iterdir() if p.is_dir() and not p.name.endswith('_smoke')):
    f = d / 'metrics.json'
    if not f.exists():
        print(d.name, '還沒有 metrics.json'); continue
    m = json.loads(f.read_text(encoding='utf-8'))
    ok = (m['hot_contrast_ratio_median'] is not None and m['hot_contrast_ratio_median'] >= 0.5 and m['hot_peak_shift_px_median'] <= 3
          and m['neg_contrast_ratio_median'] <= 1.5 and m['black_unchanged'])
    rows.append((d.name, ok, m))
    print(f"{d.name}: AUC 精修前 {m['auc_real_vs_before']:.3f} → 後 {m['auc_real_vs_after']:.3f}｜KID 前 {m['kid_before'][0]:.3f} → 後 {m['kid_after'][0]:.3f}｜"
          f"熱斑對比保留 {m['hot_contrast_ratio_median']:.2f}、位移 {m['hot_peak_shift_px_median']:.1f}px、負例放大 {m['neg_contrast_ratio_median']:.2f}、"
          f"黑不變 {m['black_unchanged']}、平均改動 {m['mean_abs_change']:.2f}｜內容關卡 {'過' if ok else '不過'}")
ok = [r for r in rows if r[1]]
if ok:
    ok.sort(key=lambda r: r[2]['auc_real_vs_after'])
    best = ok[0]
    ties = [r for r in ok if r[2]['auc_real_vs_after'] - best[2]['auc_real_vs_after'] < 0.02]
    best = min(ties, key=lambda r: r[2]['kid_after'][0])
    print('挑選：', best[0])
else:
    print('挑選：沒有一組過內容關卡')
