# rescore_color_test.ps1 - rescore the 11/17 colour-input IR classifier (all-flight models, seeds 1..5, last.pt) on the seg-0 test
# colour crops with the current classify_crops.py, which also writes the unrounded lp_cls (the 11/17 files only have p_cls rounded to
# 5 decimals). Test-image inference only (automatic scores); no labels, no leaderboard information. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { Write-Output 'no root'; exit 2 }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\rescore_color_test.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$TestCol = "$Root\runs\research_20261117\crops_ir_test_color"
$Out = "$Root\runs\research_20261121\color_test_lp"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
if (-not (Test-Path "$TestCol\manifest_IR.csv")) { 'DONE exit=6 stage=no_test_color_crops' | Out-File -Encoding ascii $Done; exit 6 }
New-Item -ItemType Directory -Force -Path $Out | Out-Null
foreach ($s in 1, 2, 3, 4, 5) {
    $W = "$Root\runs\cls\ir_rect_noctx_color_he_s$s\last.pt"
    if (-not (Test-Path $W)) { "DONE exit=7 stage=no_weights_s$s" | Out-File -Encoding ascii $Done; exit 7 }
    $O = "$Out\cls_ir_color_he_s${s}_test_lp.json"
    if (Test-Path $O) { continue }
    Write-Output ("[free] D: {0:N2} GB" -f ((Get-PSDrive D).Free / 1GB))
    Write-Output "[score] s$s $(Get-Date -Format s)"
    & $Py -B -X utf8 "$Root\code\src\spkit\classify_crops.py" --weights $W --crops $TestCol --mod IR --out $O 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=score_s$s" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
