# cls_ir_bnoctx_simrender.ps1 - B recipe + rendering simulation (11/17): exactly the B recipe (module only, 12 epochs, bs 128,
# no per-image norm, features on) but with p_sim 0.5 swapping in one of two simulated pseudo-color renderings of the same
# training crops: q95 4:4:4 (crops_rect_simreal, built 11/16) and q95 4:2:0 (crops_rect_sim420, built here). Both use the
# per-image quantile stretch with the top 0.9% clipped. Seeds 1..5; each model is scored on the seg-0/test crops, the original
# gray-frame crops and the three rendered gray-frame crops (rendering control). ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\cls_ir_bnoctx_simrender.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"
$T = "$Root\data\train\9_16_train_set\train"
$G = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$Lut = "$Root\data\derived\ironbow_lut.json"
$Sim444 = "$Root\data\derived\crops_rect_simreal"
$Sim420 = "$Root\data\derived\crops_rect_sim420"
$Res = "$Root\runs\research_20261117"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
if (-not (Test-Path "$Sim444\manifest_IR.csv")) { "DONE exit=7 stage=missing_sim444" | Out-File -Encoding ascii $Done; exit 7 }
if (-not (Test-Path "$Sim420\manifest_IR.csv")) {
    if (Test-Path $Sim420) { "DONE exit=4 stage=sim420_incomplete" | Out-File -Encoding ascii $Done; exit 4 }
    & $Py -B -X utf8 "$Root\code\tools\build_crops.py" --train $T --groups $G --mod IR --out $Sim420 --rect --jitter 1 --ironbow $Lut --simulate-ironbow --simulate-mode quantile --clip-frac 0.009 --sim-quality 95 --sim-sampling 420 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=build_sim420" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
$Eval = @("$Root\runs\submit\v5c\crops_ir", "$Res\crops_ir_gray_q95_444_nearest", "$Res\crops_ir_gray_q95_420_nearest", "$Res\crops_ir_gray_q95_420_luma")
$EvalName = @('test', 'gray444n', 'gray420n', 'gray420l')
foreach ($s in 1, 2, 3, 4, 5) {
    $Out = "$Root\runs\cls\ir_rect_noctx_simrender_s$s"
    if (Test-Path $Out) { "DONE exit=5 stage=out_exists_s$s" | Out-File -Encoding ascii $Done; exit 5 }
    Write-Output "[train] seed $s $(Get-Date -Format s)"
    & $Py -B -X utf8 "$Root\code\src\spkit\train_cls.py" --crops "$Root\data\derived\crops_rect" --mod IR --groups $G --train-all --out $Out --epochs 12 --bs 128 --no-context --sim-crops "$Sim444,$Sim420" --p-sim 0.5 --seed $s 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=train_s$s" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
    for ($e = 0; $e -lt $Eval.Count; $e++) {
        & $Py -B -X utf8 "$Root\code\src\spkit\classify_crops.py" --weights "$Out\last.pt" --crops $Eval[$e] --mod IR --out ("$Res\cls_ir_simrender_s$s" + "_" + $EvalName[$e] + ".json") 2>&1 | ForEach-Object { "$_" }
        if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=classify_s$s" + "_" + $EvalName[$e] | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
    }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
