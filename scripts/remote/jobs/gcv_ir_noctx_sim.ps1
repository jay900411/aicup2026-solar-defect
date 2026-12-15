# gcv_ir_noctx_sim.ps1 - IR cross-flight folds A,B,C: module-only + pseudo-color simulation substitution (fixed/stretch/quantile, p_sim 0.5), 12 epochs;
# then evaluate old (no sim) vs new (sim) fold models on native and the three simulated inputs. ASCII only.
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$G = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$D = "$Root\data\derived"
$S = "$D\crops_rect_sim_fixed,$D\crops_rect_sim_stretch,$D\crops_rect_sim_quantile"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\run_py.ps1" -Tag gcv_ir_noctx_sim -Script "tools\gcv_cls.py" -ArgList "'--root;$Root;--tag;gcv_ir_noctx_sim;--epochs;12;--folds;A,B,C;--mods;IR;--no-context;--save-val-every-epoch;--sim-crops;$S;--p-sim;0.5'"
$C = "native=$D\crops_rect;fixed=$D\crops_rect_sim_fixed;stretch=$D\crops_rect_sim_stretch;quantile=$D\crops_rect_sim_quantile"
foreach ($f in 'A', 'B', 'C') {
  foreach ($t in 'gcv_ir_noctx_ep', 'gcv_ir_noctx_sim') {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\run_py.ps1" -Tag "simrob_$($t)_$f" -Script "tools\eval_sim_robust.py" -ArgList "'--weights;$Root\runs\gcv\$t\IR_$f\last.pt;--fold;$f;--groups;$G;--crops;$C'"
  }
}
