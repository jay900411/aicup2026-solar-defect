# sim_robust_ir.ps1 - build IR GT crops (rect, jitter 1) under three pseudo-color simulations, then evaluate the cross-flight fold-B module-only model on fold-B rows for native vs simulated inputs. ASCII only.
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$T = "$Root\data\train\9_16_train_set\train"
$G = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$Lut = "$Root\data\derived\ironbow_lut.json"
foreach ($m in 'fixed', 'stretch', 'quantile') {
  & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\run_py.ps1" -Tag "crops_ir_sim_$m" -Script "tools\build_crops.py" -ArgList "'--train;$T;--groups;$G;--mod;IR;--out;$Root\data\derived\crops_rect_sim_$m;--rect;--jitter;1;--ironbow;$Lut;--simulate-ironbow;--simulate-mode;$m;--clip-frac;0.005'"
}
$C = "native=$Root\data\derived\crops_rect;fixed=$Root\data\derived\crops_rect_sim_fixed;stretch=$Root\data\derived\crops_rect_sim_stretch;quantile=$Root\data\derived\crops_rect_sim_quantile"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\run_py.ps1" -Tag sim_robust_ir -Script "tools\eval_sim_robust.py" -ArgList "'--weights;$Root\runs\gcv\gcv_ir_noctx_ep\IR_B\last.pt;--fold;B;--groups;$G;--crops;$C'"
