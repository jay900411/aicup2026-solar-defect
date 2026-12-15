# cls_ir_bnoctx_simhe.ps1 - B recipe + seg-0 measured rendering simulation (11/17): the simrender recipe (module only,
# 12 epochs, bs 128, no per-image norm, features on, p_sim 0.5 over two simulated sets) with the AGC changed from the
# per-image quantile stretch to per-frame histogram equalization (measured on seg-0: per-frame palette-level histograms are
# nearly flat). Whole frame: equalize -> palette -> chroma downsampled (1/4 measured; 1/2 variant) -> JPEG q95 4:4:4 -> the
# same nearest-color inversion used on the test frames, then module crops. Seeds 1..5, scored on the seg-0/test crops.
# No leaderboard information is used. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\cls_ir_bnoctx_simhe.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"
$T = "$Root\data\train\9_16_train_set\train"
$G = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$Lut = "$Root\data\derived\ironbow_lut.json"
$Res = "$Root\runs\research_20261117"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
$SimNames = @('c4', 'c2')
$SimChroma = @('4', '2')
$SimDirs = @()
for ($i = 0; $i -lt $SimNames.Count; $i++) {
    $D = "$Root\data\derived\crops_rect_simhe_" + $SimNames[$i]
    $SimDirs += $D
    if (Test-Path "$D\manifest_IR.csv") { Write-Output "[sim] reuse $D"; continue }
    if (Test-Path $D) { "DONE exit=4 stage=sim_incomplete_" + $SimNames[$i] | Out-File -Encoding ascii $Done; exit 4 }
    Write-Output "[sim] build $D $(Get-Date -Format s)"
    & $Py -B -X utf8 "$Root\code\tools\build_crops.py" --train $T --groups $G --mod IR --out $D --rect --jitter 1 --ironbow $Lut --simulate-ironbow --simulate-mode he --sim-quality 95 --sim-chroma-down $SimChroma[$i] 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=build_sim_" + $SimNames[$i] | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
$SimArg = $SimDirs -join ','
foreach ($s in 1, 2, 3, 4, 5) {
    $Out = "$Root\runs\cls\ir_rect_noctx_simhe_s$s"
    if (Test-Path $Out) { "DONE exit=5 stage=out_exists_s$s" | Out-File -Encoding ascii $Done; exit 5 }
    Write-Output "[train] seed $s $(Get-Date -Format s)"
    & $Py -B -X utf8 "$Root\code\src\spkit\train_cls.py" --crops "$Root\data\derived\crops_rect" --mod IR --groups $G --train-all --out $Out --epochs 12 --bs 128 --no-context --sim-crops $SimArg --p-sim 0.5 --seed $s 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=train_s$s" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
    & $Py -B -X utf8 "$Root\code\src\spkit\classify_crops.py" --weights "$Out\last.pt" --crops "$Root\runs\submit\v5c\crops_ir" --mod IR --out "$Res\cls_ir_simhe_s${s}_test.json" 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=classify_s$s" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
