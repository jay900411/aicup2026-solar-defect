# day2_base.ps1 - build v5 then v5c (v3a + official baseline anomaly boxes). ASCII only.
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\jobs\submit_v5.ps1"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$Root\scripts\jobs\submit_v5c.ps1"
