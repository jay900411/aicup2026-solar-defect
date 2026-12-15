# cls_ir_nohv_all.ps1 - the production B recipe (ir_rect_noctx_all: module only, --train-all, 12 epochs, bs 128, features on)
# trained WITHOUT flip augmentation (--no-hflip --no-vflip), then scored on the production test IR crops (runs\submit\v5c\crops_ir,
# the same crops the production B scores in runs\submit\v5c\cls_ir.json). Launched only after the 11/18 07:18 registered
# multi-seed leave-group-out re-judgment passes. Usage: -File cls_ir_nohv_all.ps1 -Seed <int>. ASCII only.
param([int]$Seed = 0)
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\cls_ir_nohv_all_s$Seed.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"; $env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONPATH = "$Root\code\src"
$env:HF_HOME = "$Root\cache\hf"; $env:TORCH_HOME = "$Root\cache\torch"
$G = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$Out = "$Root\runs\cls\ir_rect_noctx_nohv_all_s$Seed"
$Res = "$Root\runs\research_20261118"
$Crops = "$Root\runs\submit\v5c\crops_ir"
Set-Location "$Root\code"
Write-Output "[start] $(Get-Date -Format s) seed=$Seed"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
if (Test-Path $Out) { "DONE exit=5 stage=out_exists" | Out-File -Encoding ascii $Done; exit 5 }
if (-not (Test-Path $Crops)) { "DONE exit=6 stage=missing_crops" | Out-File -Encoding ascii $Done; exit 6 }
New-Item -ItemType Directory -Force -Path $Res | Out-Null
$Json = "$Res\cls_ir_nohv_all_s$Seed.json"
if (Test-Path $Json) { "DONE exit=7 stage=json_exists" | Out-File -Encoding ascii $Done; exit 7 }
& $Py -B -X utf8 "$Root\code\src\spkit\train_cls.py" --crops "$Root\data\derived\crops_rect" --mod IR --groups $G --train-all --out $Out --epochs 12 --bs 128 --no-context --save-epochs 12 --seed $Seed --no-hflip --no-vflip 2>&1 | ForEach-Object { "$_" }
if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=train" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
& $Py -B -X utf8 "$Root\code\src\spkit\classify_crops.py" --weights "$Out\ep12.pt" --crops $Crops --mod IR --out $Json 2>&1 | ForEach-Object { "$_" }
if ($LASTEXITCODE -ne 0) { "DONE exit=$LASTEXITCODE stage=classify" | Out-File -Encoding ascii $Done; exit $LASTEXITCODE }
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
