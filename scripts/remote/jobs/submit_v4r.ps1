# submit_v4r.ps1 - v4r test submission: v4 plus the hotspot shape rule (no EO crack: band_ratio>=2.5 diode else hidden), nothing else changed. Base:: identical to v1b (detectors, EO classifier, rules) except IR hotspots = module-only IR CNN trained with pseudo-color simulation substitution (ep12, thr 0.05), no relhot. Only change vs v3a: the IR classifier weights. Crack cause rule uses only CNN hotspots with p>=0.5 (pre-relhot). ASCII only.
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$A = "--root;$Root;--tag;v4r"
$A += ";--det-eo;$Root\runs\det\eo_foldA\weights\best.pt;--det-ir;$Root\runs\det\ir_foldA\weights\best.pt"
$A += ";--cls-eo;$Root\runs\cls\eo_rect_all\last.pt;--cls-ir;$Root\runs\cls\ir_rect_noctx_sim_all\ep12.pt"
$A += ";--no-snap-colored;--cat-mode;rule;--small-frac;0.2;--rule-thr-hot;0.5;--diode-band-thr;2.5;--thr-hotspot;0.05"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\run_py.ps1" -Tag submit_v4r -Script "src\spkit\run_test_pipeline.py" -ArgList "'$A'"
