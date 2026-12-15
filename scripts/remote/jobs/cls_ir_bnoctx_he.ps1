# cls_ir_bnoctx_he.ps1 - per-frame histogram equalization (11/17): the real seg-0 pseudo-color frames come from a
# histogram-equalizing AGC (per-frame level histograms are nearly flat), while the training gray frames are linear AGC.
# Equalize every IR frame (non-black pixels) before cropping, for training AND test, then train the B recipe (module only,
# 12 epochs, bs 128, no per-image norm) on the equalized crops. Equalization depends only on ranks, so it is invariant to
# any monotonic per-frame stretch. Seeds 1..5; scored on the equalized test crops. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\cls_ir_bnoctx_he.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"
$T = "$Root\data\train\9_16_train_set\train"
$G = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$Lut = "$Root\data\derived\ironbow_lut.json"
$D = "$Root\data\derived"
$Sub = "$Root\runs\submit\v5c"
$Res = "$Root\runs\research_20261117"
$TrainHe = "$D\crops_rect_he"
$TestHe = "$Res\crops_ir_he"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
if (-not (Test-Path "$TrainHe\manifest_IR.csv")) {
    if (Test-Path $TrainHe) { "DONE exit=4 stage=train_crops_incomplete" | Out-File -Encoding ascii $Done; exit 4 }
    & $Py -B -X utf8 "$Root\code\tools\build_crops.py" --train $T --groups $G --mod IR --out $TrainHe --rect --jitter 1 --frame-eq he 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=build_train_he" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
if (-not (Test-Path "$TestHe\manifest_IR.csv")) {
    if (Test-Path $TestHe) { "DONE exit=4 stage=test_crops_incomplete" | Out-File -Encoding ascii $Done; exit 4 }
    & $Py -B -X utf8 "$Root\code\tools\build_crops.py" --pred "$Sub\det_ir.json" --image-root "$Root\data\test\9_30_test_set" --mod IR --out $TestHe --ironbow $Lut --eo-pred "$Sub\eo_labels.json" --size 80x128 --frame-eq he 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=build_test_he" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
foreach ($s in 1, 2, 3, 4, 5) {
    $Out = "$Root\runs\cls\ir_rect_noctx_he_s$s"
    if (Test-Path $Out) { "DONE exit=5 stage=out_exists_s$s" | Out-File -Encoding ascii $Done; exit 5 }
    Write-Output "[train] seed $s $(Get-Date -Format s)"
    & $Py -B -X utf8 "$Root\code\src\spkit\train_cls.py" --crops $TrainHe --mod IR --groups $G --train-all --out $Out --epochs 12 --bs 128 --no-context --seed $s 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=train_s$s" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
    & $Py -B -X utf8 "$Root\code\src\spkit\classify_crops.py" --weights "$Out\last.pt" --crops $TestHe --mod IR --out "$Res\cls_ir_he_s$s.json" 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=classify_s$s" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
