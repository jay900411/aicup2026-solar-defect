# det_hr1920.ps1 - train OBB detectors at imgsz 1920 for a given fold and modality list (one training at a time).
# Why (2026-11-20): fold D at 1920 is the held-out test of training resolution; if it passes the registered gate, the same
# recipe is retrained on the production split (fold A: holds out G04, the isolated-module group) to make test predictions.
# Recipe = fold D 1920 run: YOLO11x-OBB, 60 epochs, batch 2, imgsz 1920; IR kv hsv_h=0 hsv_s=0 flipud=0.5; EO kv flipud=0.5.
# Usage: -File det_hr1920.ps1 -Fold A -Mods IR      (or -Mods IR,EO). ASCII only.
param([string]$Fold = 'A', [string[]]$Mods = @('IR'))
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Tag = "fold${Fold}_" + ($Mods -join '')
$Done = "$Root\logs\det_hr1920_$Tag.DONE"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:YOLO_CONFIG_DIR = "$Root\cache\yolo"; $env:PYTHONPATH = "$Root\code\src"
Write-Output "[start] $Tag $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
$kvs = @{ 'IR' = @('hsv_h=0', 'hsv_s=0', 'flipud=0.5'); 'EO' = @('flipud=0.5') }
foreach ($m in $Mods) {
    if (-not (Test-Path "$Root\data\derived\obb_${m}_fold${Fold}\data.yaml")) { Write-Output "missing dataset obb_${m}_fold${Fold}"; "DONE exit=4 stage=dataset_$m" | Out-File -Encoding ascii $Done; exit 4 }
}
Set-Location "$Root\models\pretrained"
foreach ($m in $Mods) {
    $name = ($m.ToLower()) + "_fold${Fold}_hr1920"
    if (Test-Path "$Root\runs\det\$name") { Write-Output "run exists: $name; refusing"; "DONE exit=5 stage=run_exists_$name" | Out-File -Encoding ascii $Done; exit 5 }
    Write-Output "[train] $m $name $(Get-Date -Format s)"
    $a = @('-X', 'utf8', "$Root\code\src\spkit\train_obb.py", '--data', "$Root\data\derived\obb_${m}_fold${Fold}\data.yaml", '--name', $name, '--model', 'yolo11x-obb.pt',
           '--imgsz', '1920', '--epochs', '60', '--batch', '2', '--project', "$Root\runs\det", '--kv') + $kvs[$m]
    & $Py @a 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=train_$name" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
    Write-Output "[done] $name $(Get-Date -Format s)"
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
