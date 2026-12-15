# train_obb.ps1 - train the final YOLO11-OBB detector on the 5090 (detached via wmi_start.ps1). ASCII only.
# Usage: powershell -File train_obb.ps1 -Data <data.yaml> -Name <run_name> [-Model yolo11x-obb.pt] [-Imgsz 1280] [-Epochs 100] [-Batch 8] [-Kv "hsv_h=0 hsv_s=0"]
param([string]$Data, [string]$Name, [string]$Model = "yolo11x-obb.pt", [int]$Imgsz = 1280, [int]$Epochs = 100, [int]$Batch = 8, [string]$Kv = "")
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Py = "$Root\envs\py311\python.exe"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:YOLO_CONFIG_DIR = "$Root\cache\yolo"; $env:PYTHONPATH = "$Root\code\src"
New-Item -ItemType Directory -Force -Path "$Root\models\pretrained" | Out-Null
Set-Location "$Root\models\pretrained"
Write-Output "[start] $(Get-Date -Format s) data=$Data name=$Name model=$Model imgsz=$Imgsz epochs=$Epochs batch=$Batch kv=$Kv"
$args = @("-X", "utf8", "$Root\code\src\spkit\train_obb.py", "--data", $Data, "--name", $Name, "--model", $Model, "--imgsz", "$Imgsz", "--epochs", "$Epochs", "--batch", "$Batch", "--project", "$Root\runs\det")
if ($Kv -ne "") { $args += "--kv"; $args += ($Kv -split ",") }
& $Py @args 2>&1 | ForEach-Object { "$_" }
Write-Output "[exit] $LASTEXITCODE $(Get-Date -Format s)"
"DONE exit=$LASTEXITCODE" | Out-File -FilePath "$Root\logs\train_$Name.DONE" -Encoding ascii
