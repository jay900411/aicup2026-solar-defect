# cls_ir_color_he.ps1 - colour-input IR classifier (11/17): training frames are forward-rendered with the seg-0 measured
# rendering (per-frame histogram equalization -> palette -> chroma downsampled 1/4, variant 1/2 -> JPEG q95 4:4:4) and kept
# in colour (no inversion); test pseudo-colour frames are fed in their original colour (build_crops --keep-color).
# Relative-temperature features still use the LUT-inverted gray. B recipe otherwise (module only, 12 epochs, bs 128, no norm,
# features on); main crops = 1/4 chroma set, p_sim 0.5 swaps in the 1/2 chroma set. Seeds 1..5, scored on the test crops.
# Controlled comparison with cls_ir_bnoctx_simhe (same rendering, gray + inversion). No leaderboard information. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\cls_ir_color_he.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"
$T = "$Root\data\train\9_16_train_set\train"
$G = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$Lut = "$Root\data\derived\ironbow_lut.json"
$Sub = "$Root\runs\submit\v5c"
$Res = "$Root\runs\research_20261117"
$TestCol = "$Res\crops_ir_test_color"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
$Names = @('c4', 'c2')
$Chroma = @('4', '2')
$Dirs = @()
for ($i = 0; $i -lt $Names.Count; $i++) {
    $D = "$Root\data\derived\crops_rect_color_he_" + $Names[$i]
    $Dirs += $D
    if (Test-Path "$D\manifest_IR.csv") { Write-Output "[train crops] reuse $D"; continue }
    if (Test-Path $D) { "DONE exit=4 stage=train_crops_incomplete_" + $Names[$i] | Out-File -Encoding ascii $Done; exit 4 }
    Write-Output "[train crops] build $D $(Get-Date -Format s)"
    & $Py -B -X utf8 "$Root\code\tools\build_crops.py" --train $T --groups $G --mod IR --out $D --rect --jitter 1 --ironbow $Lut --simulate-ironbow --simulate-mode he --sim-quality 95 --sim-chroma-down $Chroma[$i] --keep-color 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=build_train_" + $Names[$i] | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
if (-not (Test-Path "$TestCol\manifest_IR.csv")) {
    if (Test-Path $TestCol) { "DONE exit=4 stage=test_crops_incomplete" | Out-File -Encoding ascii $Done; exit 4 }
    Write-Output "[test crops] build $TestCol $(Get-Date -Format s)"
    & $Py -B -X utf8 "$Root\code\tools\build_crops.py" --pred "$Sub\det_ir.json" --image-root "$Root\data\test\9_30_test_set" --mod IR --out $TestCol --ironbow $Lut --eo-pred "$Sub\eo_labels.json" --size 80x128 --keep-color 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=build_test" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
foreach ($s in 1, 2, 3, 4, 5) {
    $Out = "$Root\runs\cls\ir_rect_noctx_color_he_s$s"
    if (Test-Path $Out) { "DONE exit=5 stage=out_exists_s$s" | Out-File -Encoding ascii $Done; exit 5 }
    Write-Output "[train] seed $s $(Get-Date -Format s)"
    & $Py -B -X utf8 "$Root\code\src\spkit\train_cls.py" --crops $Dirs[0] --mod IR --groups $G --train-all --out $Out --epochs 12 --bs 128 --no-context --color --sim-crops $Dirs[1] --p-sim 0.5 --seed $s 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=train_s$s" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
    & $Py -B -X utf8 "$Root\code\src\spkit\classify_crops.py" --weights "$Out\last.pt" --crops $TestCol --mod IR --out "$Res\cls_ir_color_he_s${s}_test.json" 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=classify_s$s" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
