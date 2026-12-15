# train_ir_seg0style.ps1 - fine-tune the IR multi-class detector (solar_panel, hotspot) on seg-0-style RGB renders of the
# training IR frames (per-frame histogram equalization + ironbow palette + chroma/4 + JPEG95 4:4:4; built by
# prep_seg0style_remote.py into data\derived\obb_IR_seg0style_mc). Start: runs\det\ir_all_mc best.pt. yolo11x-obb, imgsz 1280,
# 20 epochs, batch 4, no colour jitter. Used as a whole-frame RGB hotspot ranker for seg 0 (11/24). ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\ir_seg0style.DONE"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:YOLO_CONFIG_DIR = "$Root\cache\yolo"; $env:PYTHONPATH = "$Root\code\src"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
if (-not (Test-Path "$Root\data\derived\obb_IR_seg0style_mc\data.yaml")) { "DONE exit=6 stage=no_dataset" | Out-File -Encoding ascii $Done; exit 6 }
if (-not (Test-Path "$Root\runs\det\ir_all_mc\weights\best.pt")) { "DONE exit=7 stage=no_start_weights" | Out-File -Encoding ascii $Done; exit 7 }
if (Test-Path "$Root\runs\det\ir_seg0style_mc") { "DONE exit=5 stage=run_exists" | Out-File -Encoding ascii $Done; exit 5 }
New-Item -ItemType Directory -Force -Path "$Root\models\pretrained" | Out-Null
Set-Location "$Root\models\pretrained"
$a = @('-X', 'utf8', "$Root\code\src\spkit\train_obb.py", '--data', "$Root\data\derived\obb_IR_seg0style_mc\data.yaml", '--name', 'ir_seg0style_mc',
       '--model', "$Root\runs\det\ir_all_mc\weights\best.pt", '--imgsz', '1280', '--epochs', '20', '--batch', '4', '--project', "$Root\runs\det",
       '--kv', 'hsv_h=0', 'hsv_s=0', 'hsv_v=0', 'flipud=0.5', 'close_mosaic=5')
& $Py @a 2>&1 | ForEach-Object { "$_" }
if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=train" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
