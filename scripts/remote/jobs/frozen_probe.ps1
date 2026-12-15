# frozen_probe.ps1 - run tools/frozen_probe_remote.py (registered 2026-11-21 02:44): B G04 comparator on c4 (orig / EO zeroed),
# frozen DINOv2-B/14 and convnext_tiny features, leave-one-flight-out linear probe on real training labels, and seg-0 test scores.
# Training labels only; the test set gets automatic inference only. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { Write-Output 'no root'; exit 2 }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\frozen_probe.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$env:HF_HOME = "$Root\cache\hf"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
Write-Output ("[free] D: {0:N2} GB" -f ((Get-PSDrive D).Free / 1GB))
& $Py -B -X utf8 "$Root\code\tools\frozen_probe_remote.py" 2>&1 | ForEach-Object { "$_" }
$rc = $LASTEXITCODE
Write-Output "[exit] $rc $(Get-Date -Format s)"
"DONE exit=$rc stage=full" | Out-File -Encoding ascii $Done
exit $rc
