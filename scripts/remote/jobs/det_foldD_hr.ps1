# det_foldD_hr.ps1 - fold D detectors (held out: dense small groups G08, G09, G12) retrained at a higher input resolution.
# Why (2026-11-20): IR ground truth of G08/G09/G11/G12 sits on a 1/3-pixel lattice (annotated on 3x images), while the detector
# trains at imgsz 1280 (2x for 640-wide IR); EO trains at 1280 for 1920-wide images (0.67x). Training resolution was never tested.
# Same recipe as fold D / fold E except imgsz: IR imgsz 1920 (3x), EO imgsz 1920 (native). Reuses obb_{IR,EO}_foldD datasets.
# One training at a time; IR first, then EO. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\det_foldD_hr.DONE"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:YOLO_CONFIG_DIR = "$Root\cache\yolo"; $env:PYTHONPATH = "$Root\code\src"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
foreach ($m in @('IR', 'EO')) {
    if (-not (Test-Path "$Root\data\derived\obb_${m}_foldD\data.yaml")) { Write-Output "missing dataset obb_${m}_foldD"; "DONE exit=4 stage=dataset_$m" | Out-File -Encoding ascii $Done; exit 4 }
}
Set-Location "$Root\models\pretrained"
$runs = @(@('IR', 'ir_foldD_hr1920', @('hsv_h=0', 'hsv_s=0', 'flipud=0.5')), @('EO', 'eo_foldD_hr1920', @('flipud=0.5')))
foreach ($r in $runs) {
    $m = $r[0]; $name = $r[1]; $kv = $r[2]
    if (Test-Path "$Root\runs\det\$name") { Write-Output "run exists: $name; refusing"; "DONE exit=5 stage=run_exists_$name" | Out-File -Encoding ascii $Done; exit 5 }
    Write-Output "[train] $m $name $(Get-Date -Format s)"
    $a = @('-X', 'utf8', "$Root\code\src\spkit\train_obb.py", '--data', "$Root\data\derived\obb_${m}_foldD\data.yaml", '--name', $name, '--model', 'yolo11x-obb.pt',
           '--imgsz', '1920', '--epochs', '60', '--batch', '2', '--project', "$Root\runs\det", '--kv') + $kv
    & $Py @a 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=train_$name" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
    Write-Output "[done] $name $(Get-Date -Format s)"
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
