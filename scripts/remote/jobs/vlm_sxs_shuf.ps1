# vlm_sxs_shuf.ps1 - rerun tools/vlm_sxs_seg0.py with tile order shuffled inside each grid (seeds 1,2,3; one model load).
# Purpose (2026-11-21): separate grid-position bias from content signal for the v22d selection. Test-image inference only; no labels. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { Write-Output 'no root'; exit 2 }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\vlm_sxs_shuf.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
& $Py -B -X utf8 "$Root\code\tools\vlm_sxs_seg0.py" --items runs\research_20261121\sxs_items.json --out runs\research_20261121\vlm_sxs_32b_shuf.json --batch 4 --shuffle-seeds 1,2,3 2>&1 | ForEach-Object { "$_" }
$rc = $LASTEXITCODE
Write-Output "[exit] $rc $(Get-Date -Format s)"
"DONE exit=$rc stage=full" | Out-File -Encoding ascii $Done
exit $rc
