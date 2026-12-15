# det_foldE.ps1 - fold E (validation = G04 + dense small groups G08, G09, G12): every held-out group then has two detectors that never saw it
# (G04: fold A and fold E; dense: fold D and fold E), so averaging two detectors' boxes can be evaluated honestly.
# Builds obb_IR_foldE (with ironbow round-trip copies) and obb_EO_foldE, waits for the fold D job to finish (GPU budget: one training at a time),
# then trains IR then EO with the fold D recipe (yolo11x-obb, imgsz 1280, 60 epochs, batch 2; IR kv hsv_h=0 hsv_s=0 flipud=0.5; EO kv flipud=0.5).
# Batch 2 keeps the job near 8.6 GB, inside the 14 GB shared budget. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\det_foldE.DONE"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:YOLO_CONFIG_DIR = "$Root\cache\yolo"; $env:PYTHONPATH = "$Root\code\src"
$Train = "$Root\data\train\9_16_train_set\train"
$Groups = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$Lut = "$Root\data\derived\ironbow_lut.json"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
foreach ($m in @('IR', 'EO')) {
    $out = "$Root\data\derived\obb_${m}_foldE"
    if (Test-Path $out) { Write-Output "dataset exists: $out; refusing to overwrite"; "DONE exit=4 stage=dataset_exists" | Out-File -Encoding ascii $Done; exit 4 }
    $a = @('-X', 'utf8', "$Root\code\tools\build_obb_dataset.py", '--train', $Train, '--groups', $Groups, '--mod', $m, '--fold', 'E', '--out', $out)
    if ($m -eq 'IR') { $a += @('--ironbow', $Lut) }
    & $Py @a 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=dataset_$m" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
$waited = 0
while (-not (Test-Path "$Root\logs\det_foldD_train.DONE")) {
    if ($waited -ge 240) { Write-Output 'fold D did not finish within 4 h; giving up'; "DONE exit=7 stage=wait_foldD" | Out-File -Encoding ascii $Done; exit 7 }
    Start-Sleep -Seconds 60; $waited += 1
}
Write-Output "[foldD done] waited $waited min $(Get-Date -Format s)"
New-Item -ItemType Directory -Force -Path "$Root\models\pretrained" | Out-Null
Set-Location "$Root\models\pretrained"
$runs = @(@('IR', 'ir_foldE_b2', @('hsv_h=0', 'hsv_s=0', 'flipud=0.5')), @('EO', 'eo_foldE_b2', @('flipud=0.5')))
foreach ($r in $runs) {
    $m = $r[0]; $name = $r[1]; $kv = $r[2]
    if (Test-Path "$Root\runs\det\$name") { Write-Output "run exists: $name; refusing"; "DONE exit=5 stage=run_exists_$name" | Out-File -Encoding ascii $Done; exit 5 }
    Write-Output "[train] $m $name $(Get-Date -Format s)"
    $a = @('-X', 'utf8', "$Root\code\src\spkit\train_obb.py", '--data', "$Root\data\derived\obb_${m}_foldE\data.yaml", '--name', $name, '--model', 'yolo11x-obb.pt',
           '--imgsz', '1280', '--epochs', '60', '--batch', '2', '--project', "$Root\runs\det", '--kv') + $kv
    & $Py @a 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=train_$name" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
