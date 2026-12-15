# det_foldD.ps1 - fold D (validation = dense small groups G08, G09, G12; train = all other groups incl. G04):
# build the IR (with ironbow round-trip copies) and EO OBB datasets, then train IR then EO detectors with the exact fold A recipe
# (yolo11x-obb, imgsz 1280, 60 epochs, batch 4; IR kv hsv_h=0 hsv_s=0 flipud=0.5; EO kv flipud=0.5).
# Purpose: honest held-out evaluation of box geometry on dense arrays (in-group boxes are near-memorized). Default GPU budget. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\det_foldD.DONE"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:YOLO_CONFIG_DIR = "$Root\cache\yolo"; $env:PYTHONPATH = "$Root\code\src"
$Train = "$Root\data\train\9_16_train_set\train"
$Groups = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$Lut = "$Root\data\derived\ironbow_lut.json"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
foreach ($m in @('IR', 'EO')) {
    $out = "$Root\data\derived\obb_${m}_foldD"
    if (Test-Path $out) { Write-Output "dataset exists: $out; refusing to overwrite"; "DONE exit=4 stage=dataset_exists" | Out-File -Encoding ascii $Done; exit 4 }
    $a = @('-X', 'utf8', "$Root\code\tools\build_obb_dataset.py", '--train', $Train, '--groups', $Groups, '--mod', $m, '--fold', 'D', '--out', $out)
    if ($m -eq 'IR') { $a += @('--ironbow', $Lut) }
    & $Py @a 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=dataset_$m" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
New-Item -ItemType Directory -Force -Path "$Root\models\pretrained" | Out-Null
Set-Location "$Root\models\pretrained"
$runs = @(@('IR', 'ir_foldD', @('hsv_h=0', 'hsv_s=0', 'flipud=0.5')), @('EO', 'eo_foldD', @('flipud=0.5')))
foreach ($r in $runs) {
    $m = $r[0]; $name = $r[1]; $kv = $r[2]
    if (Test-Path "$Root\runs\det\$name") { Write-Output "run exists: $name; refusing"; "DONE exit=5 stage=run_exists_$name" | Out-File -Encoding ascii $Done; exit 5 }
    Write-Output "[train] $m $name $(Get-Date -Format s)"
    $a = @('-X', 'utf8', "$Root\code\src\spkit\train_obb.py", '--data', "$Root\data\derived\obb_${m}_foldD\data.yaml", '--name', $name, '--model', 'yolo11x-obb.pt',
           '--imgsz', '1280', '--epochs', '60', '--batch', '4', '--project', "$Root\runs\det", '--kv') + $kv
    & $Py @a 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=train_$name" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
