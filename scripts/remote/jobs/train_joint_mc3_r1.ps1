# train_joint_mc3_r1.ps1 - one YOLO11x-OBB on EO+IR jointly (solar_panel / crack / hotspot), baseline-like strong recipe:
# 200 epochs, imgsz 1280, scale 0.9, translate 0.2, mixup 0.15, mosaic to the end, no vertical flip.
# Runs from a fixed code snapshot (never the shared code\ folder). All files stay on D:. Writes a DONE file with the exit code. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\submit-3ba063d"
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\joint_mc3_r1.DONE"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
$env:YOLO_CONFIG_DIR = "$Root\cache\yolo"
New-Item -ItemType Directory -Force -Path "$Root\weights" | Out-Null
Set-Location "$Root\weights"
Write-Output "[start] $(Get-Date -Format s) code=$Code"
if (Test-Path "$Root\data\derived\obb_ALL_mc3") { "DONE exit=3 stage=refuse_existing_dataset" | Out-File -Encoding ascii $Done; exit 3 }
& $Py -I -X utf8 "$Code\tools\build_joint_mc.py" --derived "$Root\data\derived" --out "$Root\data\derived\obb_ALL_mc3" 2>&1 | ForEach-Object { "$_" }
$b = $LASTEXITCODE
if ($b -ne 0) { "DONE exit=$b stage=build" | Out-File -Encoding ascii $Done; exit $b }
& $Py -I -X utf8 "$Code\src\spkit\train_obb.py" --data "$Root\data\derived\obb_ALL_mc3\data.yaml" --name joint_mc3 --model yolo11x-obb.pt --imgsz 1280 --epochs 200 --batch 4 --project "$Root\runs\det" --kv scale=0.9 translate=0.2 mixup=0.15 mosaic=1.0 close_mosaic=0 flipud=0.0 fliplr=0.5 hsv_h=0.015 hsv_s=0.7 hsv_v=0.4 patience=300 2>&1 | ForEach-Object { "$_" }
$t = $LASTEXITCODE
Write-Output "[exit] $t $(Get-Date -Format s)"
"DONE exit=$t stage=train" | Out-File -Encoding ascii $Done
exit $t
