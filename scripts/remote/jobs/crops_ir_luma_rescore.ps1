# crops_ir_luma_rescore.ps1 - luma-only pseudo-color inversion (11/17): rebuild the v5c test IR crops with --ironbow-mode luma
# (same det_ir.json, same eo_labels.json, same 80x128 size; new folder, nothing overwritten), then score them with B
# (ir_rect_noctx_all/ep12) and the five B-recipe seeds (ir_rect_noctx_all_s1..s5/last.pt). Used to test whether the
# inversion drives the seg-0 seed disagreement (registered in experiments.md before results). ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\crops_ir_luma_rescore.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$Sub = "$Root\runs\submit\v5c"
$Res = "$Root\runs\research_20261117"
$Crops = "$Res\crops_ir_luma"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
New-Item -ItemType Directory -Force -Path $Res | Out-Null
if (Test-Path "$Crops\manifest_IR.csv") {
    Write-Output "[crops] reuse existing $Crops"
} elseif (Test-Path $Crops) {
    "DONE exit=4 stage=crops_incomplete" | Out-File -Encoding ascii $Done; exit 4
} else {
    & $Py -B -X utf8 "$Root\code\tools\build_crops.py" --pred "$Sub\det_ir.json" --image-root "$Root\data\test\9_30_test_set" --mod IR --out $Crops --ironbow "$Root\data\derived\ironbow_lut.json" --ironbow-mode luma --eo-pred "$Sub\eo_labels.json" --size 80x128 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=crops" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
# parallel arrays: PowerShell flattens a single nested array, so do not use @(@(name, path))
$Names = @('B', 's1', 's2', 's3', 's4', 's5')
$Weights = @("$Root\runs\cls\ir_rect_noctx_all\ep12.pt") + (1..5 | ForEach-Object { "$Root\runs\cls\ir_rect_noctx_all_s$_\last.pt" })
for ($i = 0; $i -lt $Names.Count; $i++) {
    $Name = $Names[$i]; $W = $Weights[$i]
    if (-not (Test-Path $W)) { "DONE exit=6 stage=missing_weights_$Name" | Out-File -Encoding ascii $Done; exit 6 }
    & $Py -B -X utf8 "$Root\code\src\spkit\classify_crops.py" --weights $W --crops $Crops --mod IR --out "$Res\cls_ir_luma_$Name.json" 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=classify_$Name" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
