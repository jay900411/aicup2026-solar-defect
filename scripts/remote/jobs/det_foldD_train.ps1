# det_foldD_train.ps1 - train fold D detectors (validation = dense small groups G08, G09, G12) on the already-built
# obb_IR_foldD / obb_EO_foldD datasets. Same recipe as fold A except batch 2 instead of 4: batch 4 measured 16.3 GB,
# over the 14 GB shared-GPU budget (the first attempt was stopped at epoch 1 and kept as runs/det/ir_foldD.killed_b4).
# yolo11x-obb, imgsz 1280, 60 epochs; IR kv hsv_h=0 hsv_s=0 flipud=0.5; EO kv flipud=0.5. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\det_foldD_train.DONE"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:YOLO_CONFIG_DIR = "$Root\cache\yolo"; $env:PYTHONPATH = "$Root\code\src"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
New-Item -ItemType Directory -Force -Path "$Root\models\pretrained" | Out-Null
Set-Location "$Root\models\pretrained"
$runs = @(@('IR', 'ir_foldD_b2', @('hsv_h=0', 'hsv_s=0', 'flipud=0.5')), @('EO', 'eo_foldD_b2', @('flipud=0.5')))
foreach ($r in $runs) {
    $m = $r[0]; $name = $r[1]; $kv = $r[2]
    if (-not (Test-Path "$Root\data\derived\obb_${m}_foldD\data.yaml")) { "DONE exit=6 stage=no_dataset_$m" | Out-File -Encoding ascii $Done; exit 6 }
    if (Test-Path "$Root\runs\det\$name") { Write-Output "run exists: $name; refusing"; "DONE exit=5 stage=run_exists_$name" | Out-File -Encoding ascii $Done; exit 5 }
    Write-Output "[train] $m $name $(Get-Date -Format s)"
    $a = @('-X', 'utf8', "$Root\code\src\spkit\train_obb.py", '--data', "$Root\data\derived\obb_${m}_foldD\data.yaml", '--name', $name, '--model', 'yolo11x-obb.pt',
           '--imgsz', '1280', '--epochs', '60', '--batch', '2', '--project', "$Root\runs\det", '--kv') + $kv
    & $Py @a 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=train_$name" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
