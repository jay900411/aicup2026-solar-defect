# det_ir_foldD_st.ps1 - honest simulation of detector self-training on "test" images (registered 11/16 15:18):
# fine-tune ir_foldD_b2 for a fixed 10 epochs on fold D's own training set plus pseudo-labelled G08/G09/G12 frames
# (data/derived/obb_IR_foldD_st, built beforehand by a separate script; labels = fold D + current hybrid snap, never ground truth).
# SGD lr0 0.001 (one tenth of the original), warmup 1 epoch, batch 2 (inside the 14 GB budget), same augmentation as fold D.
# The last epoch is used; no epoch is picked with ground truth. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\det_ir_foldD_st.DONE"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"; $env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:YOLO_CONFIG_DIR = "$Root\cache\yolo"; $env:PYTHONPATH = "$Root\code\src"
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
$Yaml = "$Root\data\derived\obb_IR_foldD_st\data.yaml"
if (-not (Test-Path $Yaml)) { "DONE exit=6 stage=no_dataset" | Out-File -Encoding ascii $Done; exit 6 }
if (Test-Path "$Root\runs\det\ir_foldD_st") { "DONE exit=5 stage=run_exists" | Out-File -Encoding ascii $Done; exit 5 }
Set-Location "$Root\models\pretrained"
$a = @('-X', 'utf8', "$Root\code\src\spkit\train_obb.py", '--data', $Yaml, '--name', 'ir_foldD_st', '--model', "$Root\runs\det\ir_foldD_b2\weights\best.pt",
       '--imgsz', '1280', '--epochs', '10', '--batch', '2', '--project', "$Root\runs\det",
       '--kv', 'hsv_h=0', 'hsv_s=0', 'flipud=0.5', 'optimizer=SGD', 'lr0=0.001', 'warmup_epochs=1')
& $Py @a 2>&1 | ForEach-Object { "$_" }
$t = $LASTEXITCODE
Write-Output "[exit] $t $(Get-Date -Format s)"
"DONE exit=$t stage=full" | Out-File -Encoding ascii $Done
exit $t
