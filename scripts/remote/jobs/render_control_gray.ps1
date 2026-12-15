# render_control_gray.ps1 - rendering-only control (11/17): take the GRAY test IR frames (same modality as training), simulate
# the pseudo-color rendering (per-image quantile stretch, palette, JPEG q95) with and without 4:2:0 chroma subsampling, invert
# with nearest or luma, and score with B + the five B-recipe seeds. Separates "rendering" from "new site" as the cause of the
# seg-0 seed disagreement. Uses runs/research_20261117/det_ir_gray.json (gray frames only). ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\render_control_gray.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$Sub = "$Root\runs\submit\v5c"
$Res = "$Root\runs\research_20261117"
$Det = "$Res\det_ir_gray.json"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
if (-not (Test-Path $Det)) { "DONE exit=7 stage=missing_det_gray" | Out-File -Encoding ascii $Done; exit 7 }
$Variants = @('q95_420_nearest', 'q95_420_luma', 'q95_444_nearest')
$Sampling = @('420', '420', '444')
$Mode = @('nearest', 'luma', 'nearest')
$Names = @('B', 's1', 's2', 's3', 's4', 's5')
$Weights = @("$Root\runs\cls\ir_rect_noctx_all\ep12.pt") + (1..5 | ForEach-Object { "$Root\runs\cls\ir_rect_noctx_all_s$_\last.pt" })
for ($v = 0; $v -lt $Variants.Count; $v++) {
    $Crops = "$Res\crops_ir_gray_" + $Variants[$v]
    if (Test-Path $Crops) { "DONE exit=4 stage=crops_exist_" + $Variants[$v] | Out-File -Encoding ascii $Done; exit 4 }
    & $Py -B -X utf8 "$Root\code\tools\build_crops.py" --pred $Det --image-root "$Root\data\test\9_30_test_set" --mod IR --out $Crops --ironbow "$Root\data\derived\ironbow_lut.json" --ironbow-mode $Mode[$v] --simulate-ironbow --simulate-mode quantile --clip-frac 0.009 --sim-quality 95 --sim-sampling $Sampling[$v] --eo-pred "$Sub\eo_labels.json" --size 80x128 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=crops_" + $Variants[$v] | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
    for ($i = 0; $i -lt $Names.Count; $i++) {
        & $Py -B -X utf8 "$Root\code\src\spkit\classify_crops.py" --weights $Weights[$i] --crops $Crops --mod IR --out ("$Res\cls_ir_gray_" + $Variants[$v] + "_" + $Names[$i] + ".json") 2>&1 | ForEach-Object { "$_" }
        if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=classify_" + $Variants[$v] + "_" + $Names[$i] | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
    }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
