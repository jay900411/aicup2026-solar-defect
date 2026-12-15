# train_eo_crack1600_r1.ps1 - high-resolution crack detector: YOLO11x-OBB on EO images only (same labels as obb_ALL_mc3),
# imgsz 1600, batch 2, 200 epochs, same strong recipe as joint_mc3 (scale 0.9, translate 0.2, mixup 0.15, mosaic to the end, no vertical flip).
# Runs from a fixed code snapshot (never the shared code\ folder). All files stay on D:. Writes a DONE file with the exit code. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\submit-3ba063d"
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\eo_crack1600_r1.DONE"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
$env:YOLO_CONFIG_DIR = "$Root\cache\yolo"
Set-Location "$Root\weights"
Write-Output "[start] $(Get-Date -Format s) code=$Code"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
if (Test-Path "$Root\runs\det\eo_crack1600") { "DONE exit=3 stage=refuse_existing_run" | Out-File -Encoding ascii $Done; exit 3 }
& $Py -I -X utf8 "$Code\src\spkit\train_obb.py" --data "$Root\data\derived\obb_EO_lists\data.yaml" --name eo_crack1600 --model yolo11x-obb.pt --imgsz 1600 --epochs 200 --batch 2 --project "$Root\runs\det" --kv scale=0.9 translate=0.2 mixup=0.15 mosaic=1.0 close_mosaic=0 flipud=0.0 fliplr=0.5 hsv_h=0.015 hsv_s=0.7 hsv_v=0.4 patience=300 2>&1 | ForEach-Object { "$_" }
$t = $LASTEXITCODE
Write-Output "[exit] $t $(Get-Date -Format s)"
"DONE exit=$t stage=train" | Out-File -Encoding ascii $Done
exit $t
