# submit_v2.ps1 - v2 test submission: identical to v1b except the EO classifier is the module-only (no-context) all-frames model. ASCII only.
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$A = "--root;$Root;--tag;v2"
$A += ";--det-eo;$Root\runs\det\eo_foldA\weights\best.pt;--det-ir;$Root\runs\det\ir_foldA\weights\best.pt"
$A += ";--cls-eo;$Root\runs\cls\eo_rect_noctx_all\last.pt;--cls-ir;$Root\runs\cls\ir_rect_all\last.pt"
$A += ";--no-snap-colored;--cat-mode;rule;--small-frac;0.2"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\run_py.ps1" -Tag submit_v2 -Script "src\spkit\run_test_pipeline.py" -ArgList "'$A'"
