# vlm_grade_seg0.ps1 - VLM prompt/model experiment on seg-0 measured bands (8B bf16 then 32B nf4; binary + 1-5 graded prompts).
# Approved by the team captain on 11/16 to exceed the 14 GB shared-GPU budget for this run only. Inference only, no training. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\vlm_grade_seg0.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
& $Py -B -X utf8 "$Root\code\tools\vlm_grade_seg0.py" --models 8b,32b --items runs\research_20261116\vlm_items.json --out-dir runs\research_20261116 2>&1 | ForEach-Object { "$_" }
$t = $LASTEXITCODE
Write-Output "[exit] $t $(Get-Date -Format s)"
"DONE exit=$t" | Out-File -Encoding ascii $Done
exit $t
