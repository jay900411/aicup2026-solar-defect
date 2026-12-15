# day2_shape_rule.ps1 - build v3ar then v4r (day-2 single-factor candidates: shape rule for no-crack hotspot cause). ASCII only.
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\jobs\submit_v3ar.ps1"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\jobs\submit_v4r.ps1"
