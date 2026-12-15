# cls_ir_noctx_sim_all.ps1 - final IR classifier candidate for v4: identical to cls_ir_noctx_all (all frames, module-only, 12 epochs, bs 128, checkpoint every epoch)
# plus pseudo-color simulation substitution (fixed/stretch/quantile, p_sim 0.5). ASCII only.
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$D = "$Root\data\derived"
$S = "$D\crops_rect_sim_fixed,$D\crops_rect_sim_stretch,$D\crops_rect_sim_quantile"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\run_py.ps1" -Tag cls_ir_noctx_sim_all -Script "src\spkit\train_cls.py" -ArgList "'--crops;$D\crops_rect;--mod;IR;--groups;$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv;--train-all;--out;$Root\runs\cls\ir_rect_noctx_sim_all;--epochs;12;--bs;128;--no-context;--save-epochs;1,2,3,4,5,6,7,8,9,10,11,12;--sim-crops;$S;--p-sim;0.5'"
