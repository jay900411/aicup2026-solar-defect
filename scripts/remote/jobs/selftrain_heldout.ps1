# selftrain_heldout.ps1 - unlabeled adaptation test on the leave-one-flight-out instrument (11/19 02:23 registration):
# self-train a leave-one-flight-out model on the held-out flight's unlabeled seg-0 style (c4) crops with cross-fitting, then the
# readout script compares base vs adapted with true labels. -Heldout <G02|G03|G04> -Base <weights path under runs\cls> -Tag <name>
# -Seed <int>. Training labels only for the source flights; the held-out flight's labels are masked. ASCII only.
param([string]$Heldout, [string]$Base, [string]$Tag, [string]$Seed = '0')
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\selftrain_heldout_$Tag.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s) heldout=$Heldout base=$Base tag=$Tag seed=$Seed"
if (-not $Tag) { Write-Output 'missing tag'; exit 2 }
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
& $Py -B -X utf8 "$Root\code\tools\selftrain_heldout.py" --base $Base --heldout $Heldout --out "runs\research_20261119\selftrain\$Tag" --seed $Seed 2>&1 | ForEach-Object { "$_" }
$code = $LASTEXITCODE
Write-Output "[exit] $code $(Get-Date -Format s)"
"DONE exit=$code stage=full" | Out-File -Encoding ascii $Done
exit $code
