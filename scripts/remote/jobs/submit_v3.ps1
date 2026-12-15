# submit_v3.ps1 - v3 test submission: identical to v1b (detectors, EO classifier, rules) except IR hotspots = module-only IR CNN (ep12, thr 0.1) OR relhot top-1 (thr 0.3). Crack cause rule uses only CNN hotspots with p>=0.5 (pre-relhot). ASCII only.
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$A = "--root;$Root;--tag;v3"
$A += ";--det-eo;$Root\runs\det\eo_foldA\weights\best.pt;--det-ir;$Root\runs\det\ir_foldA\weights\best.pt"
$A += ";--cls-eo;$Root\runs\cls\eo_rect_all\last.pt;--cls-ir;$Root\runs\cls\ir_rect_noctx_all\ep12.pt"
$A += ";--no-snap-colored;--cat-mode;rule;--small-frac;0.2;--rule-thr-hot;0.5;--thr-hotspot;0.1;--relhot-ir;$Root\runs\relhot\relhot_IR_logreg_orig.pkl;--relhot-k;1;--relhot-thr;0.3"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\run_py.ps1" -Tag submit_v3 -Script "src\spkit\run_test_pipeline.py" -ArgList "'$A'"
