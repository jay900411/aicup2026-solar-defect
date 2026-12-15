# eval_ir_mc.ps1 - after the IR multi-class detector finishes: (1) hotspot P/R/F1 on its 54 unseen monitor frames, (2) hotspot confidence for every v3a test module. ASCII only.
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$W = "$Root\runs\det\ir_all_mc\weights\best.pt"
$Lut = "$Root\data\derived\ironbow_lut.json"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\run_py.ps1" -Tag eval_ir_mc_val -Script "tools\eval_pdet_val.py" -ArgList "'--weights;$W;--dataset;$Root\data\derived\obb_IR_all_mc;--train;$Root\data\train\9_16_train_set\train;--mod;IR;--ironbow;$Lut'"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\run_py.ps1" -Tag eval_ir_mc_test -Script "src\spkit\det_anomaly.py" -ArgList "'--weights;$W;--det;$Root\runs\submit\v3a\det_ir.json;--image-root;$Root\data\test\9_30_test_set;--mod;IR;--ironbow;$Lut;--out;$Root\runs\submit\v3a\pdet_ir.json'"
