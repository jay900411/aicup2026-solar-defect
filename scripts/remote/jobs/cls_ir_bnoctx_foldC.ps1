# cls_ir_bnoctx_foldC.ps1 - B recipe, fold C (11/17): holds out the quiet groups G01, G05-G12 (about 7 hotspots), so every training group has held-out predictions for validating per-flight rules (false alarms on quiet flights)
# (G02 has the smallest modules, closest to seg-0). Exactly the B recipe (module only, 12 epochs, bs 128, no norm, features on,
# seed 0) without --train-all; saves the epoch-12 validation probabilities. Used to study where the B recipe's held-out errors
# sit (hotspot category, hot area, position in frame, module size) on data that has ground truth. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\cls_ir_bnoctx_foldC.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"
$G = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
foreach ($f in 'C') {
    $Out = "$Root\runs\cls\ir_rect_noctx_fold$f"
    if (Test-Path $Out) { "DONE exit=5 stage=out_exists_$f" | Out-File -Encoding ascii $Done; exit 5 }
    Write-Output "[train] fold $f $(Get-Date -Format s)"
    & $Py -B -X utf8 "$Root\code\src\spkit\train_cls.py" --crops "$Root\data\derived\crops_rect" --mod IR --groups $G --fold $f --protocol group --out $Out --epochs 12 --bs 128 --no-context --save-epochs 12 --seed 0 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=train_$f" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
