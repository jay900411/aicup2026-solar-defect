# synth_hotspot_r1b.ps1 - (rerun of r1 after fixing the smoke-test coverage check) seg-0 hotspot target-domain data generation: paste real training hotspot residual patterns (per-image
# normalized) onto confident-normal seg-0 module crops, fine-tune the per-image-normalized classifier (ep8) on real training crops
# plus synthetic positives and their unmodified targets, 4-fold cross-fit by frame. No public measurement is used as a label.
# Runs a smoke test (5 steps) first. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\synth-20261113c"
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\synth_hotspot_r1b.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
& $Py -B -X utf8 "$Code\synth_hotspot_train.py" --out runs\synth_hotspot_smoke_b --folds 1 --n-syn 64 --max-steps 5 2>&1 | ForEach-Object { "$_" }
$s = $LASTEXITCODE
if ($s -ne 0) { "DONE exit=$s stage=smoke" | Out-File -Encoding ascii $Done; exit $s }
& $Py -B -X utf8 "$Code\synth_hotspot_train.py" --out runs\synth_hotspot_r1b 2>&1 | ForEach-Object { "$_" }
$t = $LASTEXITCODE
Write-Output "[exit] $t $(Get-Date -Format s)"
"DONE exit=$t stage=full" | Out-File -Encoding ascii $Done
exit $t
