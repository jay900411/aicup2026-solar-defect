# cls_ir_norm_simreal.ps1 - IR hotspot classifier with realistic pseudo-color simulation (11/16): the norm=image recipe
# (module-only, all training data, 12 epochs, bs 128, --norm image) plus simulated crops built the way the test pseudo-color
# frames are made: per-image stretch aligned to test (quantile, top 0.9% clipped), ironbow palette, JPEG q95 with 4:4:4 chroma
# (the old v4 simulation used q90 and the OpenCV default 4:2:0). p_sim 0.5, sim crops use their own per-image norm stats.
# Seeds 0,1,2; epochs 8 and 12 are scored on the v5c test crops (same members as the reference norm=image ensemble). ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\cls_ir_norm_simreal.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"
$T = "$Root\data\train\9_16_train_set\train"
$G = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$Lut = "$Root\data\derived\ironbow_lut.json"
$Sim = "$Root\data\derived\crops_rect_simreal"
$Res = "$Root\runs\research_20261116"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
if (Test-Path $Sim) { "DONE exit=4 stage=sim_exists" | Out-File -Encoding ascii $Done; exit 4 }
& $Py -B -X utf8 "$Root\code\tools\build_crops.py" --train $T --groups $G --mod IR --out $Sim --rect --jitter 1 --ironbow $Lut --simulate-ironbow --simulate-mode quantile --clip-frac 0.009 --sim-quality 95 --sim-sampling 444 2>&1 | ForEach-Object { "$_" }
if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=build_sim" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
New-Item -ItemType Directory -Force -Path $Res | Out-Null
foreach ($s in 0, 1, 2) {
    $Out = "$Root\runs\cls\ir_norm_simreal_s$s"
    if (Test-Path $Out) { "DONE exit=5 stage=out_exists_s$s" | Out-File -Encoding ascii $Done; exit 5 }
    Write-Output "[train] seed $s $(Get-Date -Format s)"
    & $Py -B -X utf8 "$Root\code\src\spkit\train_cls.py" --crops "$Root\data\derived\crops_rect" --mod IR --groups $G --train-all --out $Out --epochs 12 --bs 128 --no-context --norm image --sim-crops $Sim --p-sim 0.5 --save-epochs 8,12 --seed $s 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=train_s$s" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
    foreach ($ep in 8, 12) {
        & $Py -B -X utf8 "$Root\code\src\spkit\classify_crops.py" --weights "$Out\ep$ep.pt" --crops "$Root\runs\submit\v5c\crops_ir" --mod IR --out "$Res\cls_ir_norm_simreal_s${s}_ep$ep.json" 2>&1 | ForEach-Object { "$_" }
        if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=classify_s${s}_ep$ep" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
    }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
