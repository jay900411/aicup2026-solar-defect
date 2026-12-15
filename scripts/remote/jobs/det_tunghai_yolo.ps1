# det_tunghai_yolo.ps1 - M11b: train a hotspot (fault) detector on the Tunghai Drone boxes, full pseudo-color frames
# (640x512, un-stretched), YOLO11s, 40 epochs, imgsz 640, batch 32, color augmentation. The detector never sees competition
# data, so the competition training set can serve as an independent true-label check afterwards. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Py = "$Root\envs\py311\python.exe"
$Tool = "$Root\code_releases\extcls-20261113a\tools\train_tunghai_yolo.py"
$Done = "$Root\logs\det_tunghai_yolo.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
& $Py -B -X utf8 $Tool --root $Root --model yolo11s.pt --epochs 40 --batch 32 --name tunghai_yolo11s 2>&1 | ForEach-Object { "$_" }
$t = $LASTEXITCODE
if ($t -ne 0) { "DONE exit=$t stage=train" | Out-File -Encoding ascii $Done; exit $t }
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
