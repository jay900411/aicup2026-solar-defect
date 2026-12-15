# vlm_full_view_seg0.ps1 - 8B VLM judged on the whole frame with the module boxed (11/17): the annotator's actual view,
# not the 2x crop. Items = v16_b seg-0 hotspots plus every member of the measured bands. Candidate within-band split signal
# for the next removal probe (its first real test is that probe). Inference only; uses test images and our own boxes; no labels.
# ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\vlm_full_view_seg0.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:SP_ROOT = $Root
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
if (-not (Test-Path "$Root\runs\research_20261117\vlm_full\items.json")) { "DONE exit=7 stage=missing_items" | Out-File -Encoding ascii $Done; exit 7 }
& $Py -B -X utf8 "$Root\code\tools\vlm_grade_seg0.py" --models 8b --view full --items runs\research_20261117\vlm_full\items.json --out-dir runs\research_20261117\vlm_full --batch 8 2>&1 | ForEach-Object { "$_" }
if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=vlm" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
