# vlm_sxs.ps1 - run tools/vlm_sxs_seg0.py (registered 2026-11-21 14:06): Qwen3-VL-32B nf4 side-by-side judgement of the same module
# across several seg-0 photos. Test-image inference only; no labels. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { Write-Output 'no root'; exit 2 }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\vlm_sxs.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
& $Py -B -X utf8 "$Root\code\tools\vlm_sxs_seg0.py" --items runs\research_20261121\sxs_items.json --out runs\research_20261121\vlm_sxs_32b.json --batch 4 2>&1 | ForEach-Object { "$_" }
$rc = $LASTEXITCODE
Write-Output "[exit] $rc $(Get-Date -Format s)"
"DONE exit=$rc stage=full" | Out-File -Encoding ascii $Done
exit $rc
