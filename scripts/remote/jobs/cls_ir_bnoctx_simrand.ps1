# cls_ir_bnoctx_simrand.ps1 - B recipe + randomized rendering (11/17): exactly the B recipe (module only, 12 epochs, bs 128,
# no per-image norm, features on) with p_sim 0.6 swapping in one of four simulated pseudo-color renderings of the same crops:
#   crops_rect_simreal   quantile stretch, q95 4:4:4
#   crops_rect_sim420    quantile stretch, q95 4:2:0
#   crops_rect_simc4     quantile stretch, chroma at 1/4 resolution, q95 4:4:4   (built here)
#   crops_rect_simlinc3  linear stretch, chroma at 1/3 resolution, q90 4:2:0      (built here)
# The real seg-0 frames have ~20% of pixels off the palette curve, closest to chroma at 1/4 resolution (experiments.md 11/17).
# Seeds 1..5; each model is scored on the v5c test crops (seg-0, other pseudo-color, gray) and the rendered gray control. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\cls_ir_bnoctx_simrand.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"
$T = "$Root\data\train\9_16_train_set\train"
$G = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$Lut = "$Root\data\derived\ironbow_lut.json"
$D = "$Root\data\derived"
$Res = "$Root\runs\research_20261117"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
foreach ($need in "$D\crops_rect_simreal", "$D\crops_rect_sim420") {
    if (-not (Test-Path "$need\manifest_IR.csv")) { "DONE exit=7 stage=missing_$need" | Out-File -Encoding ascii $Done; exit 7 }
}
$NewSim = @("$D\crops_rect_simc4", "$D\crops_rect_simlinc3")
$NewArgs = @(@('quantile', '95', '444', '4'), @('stretch', '90', '420', '3'))
for ($i = 0; $i -lt $NewSim.Count; $i++) {
    $Out = $NewSim[$i]; $p = $NewArgs[$i]
    if (Test-Path "$Out\manifest_IR.csv") { Write-Output "[sim] reuse $Out"; continue }
    if (Test-Path $Out) { "DONE exit=4 stage=sim_incomplete_$i" | Out-File -Encoding ascii $Done; exit 4 }
    & $Py -B -X utf8 "$Root\code\tools\build_crops.py" --train $T --groups $G --mod IR --out $Out --rect --jitter 1 --ironbow $Lut --simulate-ironbow --simulate-mode $p[0] --clip-frac 0.009 --sim-quality $p[1] --sim-sampling $p[2] --sim-chroma-down $p[3] 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=build_sim_$i" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
$SimList = "$D\crops_rect_simreal,$D\crops_rect_sim420,$D\crops_rect_simc4,$D\crops_rect_simlinc3"
$Eval = @("$Root\runs\submit\v5c\crops_ir", "$Res\crops_ir_gray_q95_444_nearest")
$EvalName = @('test', 'gray444n')
foreach ($s in 1, 2, 3, 4, 5) {
    $Out = "$Root\runs\cls\ir_rect_noctx_simrand_s$s"
    if (Test-Path $Out) { "DONE exit=5 stage=out_exists_s$s" | Out-File -Encoding ascii $Done; exit 5 }
    Write-Output "[train] seed $s $(Get-Date -Format s)"
    & $Py -B -X utf8 "$Root\code\src\spkit\train_cls.py" --crops "$D\crops_rect" --mod IR --groups $G --train-all --out $Out --epochs 12 --bs 128 --no-context --sim-crops $SimList --p-sim 0.6 --seed $s 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=train_s$s" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
    for ($e = 0; $e -lt $Eval.Count; $e++) {
        & $Py -B -X utf8 "$Root\code\src\spkit\classify_crops.py" --weights "$Out\last.pt" --crops $Eval[$e] --mod IR --out ("$Res\cls_ir_simrand_s$s" + "_" + $EvalName[$e] + ".json") 2>&1 | ForEach-Object { "$_" }
        if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=classify_s$s" + "_" + $EvalName[$e] | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
    }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
