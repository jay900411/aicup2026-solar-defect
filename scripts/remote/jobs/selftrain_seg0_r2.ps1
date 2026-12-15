# selftrain_seg0_r2.ps1 - seg-0 pseudo-color hotspot self-training with 4-fold cross-fitting, second version with hard negatives
# (VLM-disagree low CNN band and VLM rank 401-800 as negatives; design registered 2026-11-11 07:15).
# Runs from a fixed code snapshot (never the shared code\ folder). All files stay on D:. Writes a DONE file with the exit code. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\selftrain-20261111b"
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\selftrain_seg0_r2.DONE"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) code=$Code"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
& $Py -B -X utf8 "$Code\selftrain_seg0.py" --out runs\selftrain_seg0_r2 --epochs 4 --bs 512 --workers 8 --hard-negatives 2>&1 | ForEach-Object { "$_" }
$t = $LASTEXITCODE
Write-Output "[exit] $t $(Get-Date -Format s)"
"DONE exit=$t stage=selftrain" | Out-File -Encoding ascii $Done
exit $t
