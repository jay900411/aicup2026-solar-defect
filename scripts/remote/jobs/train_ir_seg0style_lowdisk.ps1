# train_ir_seg0style_lowdisk.ps1 - same recipe as train_ir_seg0style.ps1 (fine-tune ir_all_mc on seg-0-style RGB renders,
# yolo11x-obb, imgsz 1280, 20 epochs, batch 4, no colour jitter), but through tools\train_obb_lowdisk.py, which saves only
# the EMA half-precision weights (last_light.pt, ~110 MB) because the shared D: drive had ~0.35 GB free and the normal
# checkpoints failed with "No space left on device" (11/24 01:33). ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\ir_seg0style_lowdisk.DONE"
$Tool = "$Root\scripts\jobs\train_obb_lowdisk.py"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:YOLO_CONFIG_DIR = "$Root\cache\yolo"; $env:PYTHONPATH = "$Root\code\src"
Write-Output "[start] $(Get-Date -Format s) free_GB $([math]::Round((Get-PSDrive D).Free/1GB,2))"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
if (-not (Test-Path $Tool)) { "DONE exit=8 stage=no_tool" | Out-File -Encoding ascii $Done; exit 8 }
if (-not (Test-Path "$Root\data\derived\obb_IR_seg0style_mc\data.yaml")) { "DONE exit=6 stage=no_dataset" | Out-File -Encoding ascii $Done; exit 6 }
if (-not (Test-Path "$Root\runs\det\ir_all_mc\weights\best.pt")) { "DONE exit=7 stage=no_start_weights" | Out-File -Encoding ascii $Done; exit 7 }
New-Item -ItemType Directory -Force -Path "$Root\models\pretrained" | Out-Null
Set-Location "$Root\models\pretrained"
$a = @('-X', 'utf8', $Tool, '--data', "$Root\data\derived\obb_IR_seg0style_mc\data.yaml", '--name', 'ir_seg0style_lowdisk',
       '--model', "$Root\runs\det\ir_all_mc\weights\best.pt", '--imgsz', '1280', '--epochs', '20', '--batch', '4', '--project', "$Root\runs\det",
       '--kv', 'hsv_h=0', 'hsv_s=0', 'hsv_v=0', 'flipud=0.5', 'close_mosaic=5')
& $Py @a 2>&1 | ForEach-Object { "$_" }
if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=train" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
