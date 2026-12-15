# submit_v5.ps1 - v5: v3a plus official tutorial baseline anomaly boxes (crack,hotspot) merged onto our module boxes (tools/merge_baseline_det.py, IoU>=0.3 else added). Nothing else changed vs v3a. ASCII only.
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$A = "--root;$Root;--tag;v5"
$A += ";--det-eo;$Root\runs\det\eo_foldA\weights\best.pt;--det-ir;$Root\runs\det\ir_foldA\weights\best.pt"
$A += ";--cls-eo;$Root\runs\cls\eo_rect_all\last.pt;--cls-ir;$Root\runs\cls\ir_rect_noctx_all\ep12.pt"
$A += ";--no-snap-colored;--cat-mode;rule;--small-frac;0.2;--rule-thr-hot;0.5;--thr-hotspot;0.05;--base-sub;$Root\runs\baseline_ref\submission.json;--base-labels;crack,hotspot"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\run_py.ps1" -Tag submit_v5 -Script "src\spkit\run_test_pipeline.py" -ArgList "'$A'"
