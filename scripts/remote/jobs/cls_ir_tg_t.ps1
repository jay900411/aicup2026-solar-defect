# cls_ir_tg_t.ps1 - treatment arm of the Tunghai A/B (M11): same recipe as cls_ir_tg_base.ps1 (module-only, --norm image,
# 4 features kept, 12 epochs, bs 128) plus the Tunghai Drone crops (group EXT, train only) in data\derived\crops_rect_ext_tunghai.
# Folds A, B, C for the 3-fold cross-flight check, then all data, then score the v5c test crops with ep8 and ep12. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\extcls-20261113a\src\spkit"
$Py = "$Root\envs\py311\python.exe"
$Crops = "$Root\data\derived\crops_rect_ext_tunghai"
$Groups = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$ScoreDir = "$Root\runs\research_20261113"
$Done = "$Root\logs\cls_ir_tg_t.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) code=$Code"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
if (-not (Test-Path "$Crops\manifest_IR.csv")) { "DONE exit=4 stage=no_crops" | Out-File -Encoding ascii $Done; exit 4 }
foreach ($f in @('A', 'B', 'C', 'all')) {
  $Out = "$Root\runs\cls\ir_tg_t_fold$f"
  if (Test-Path $Out) { "DONE exit=5 stage=out_exists_$f" | Out-File -Encoding ascii $Done; exit 5 }
  if ($f -eq 'all') {
    & $Py -B -X utf8 "$Code\train_cls.py" --crops $Crops --mod IR --groups $Groups --train-all --out $Out --epochs 12 --bs 128 --no-context --norm image --save-epochs 4,8,12 2>&1 | ForEach-Object { "$_" }
  } else {
    & $Py -B -X utf8 "$Code\train_cls.py" --crops $Crops --mod IR --groups $Groups --fold $f --out $Out --epochs 12 --bs 128 --no-context --norm image --save-epochs 4,8,12 2>&1 | ForEach-Object { "$_" }
  }
  $t = $LASTEXITCODE
  if ($t -ne 0) { "DONE exit=$t stage=train_fold$f" | Out-File -Encoding ascii $Done; exit $t }
}
foreach ($ep in @(8, 12)) {
  & $Py -B -X utf8 "$Code\classify_crops.py" --weights "$Root\runs\cls\ir_tg_t_foldall\ep$ep.pt" --crops "$Root\runs\submit\v5c\crops_ir" --mod IR --out "$ScoreDir\cls_ir_tg_t_ep$ep.json" 2>&1 | ForEach-Object { "$_" }
  $c = $LASTEXITCODE
  if ($c -ne 0) { "DONE exit=$c stage=classify_ep$ep" | Out-File -Encoding ascii $Done; exit $c }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
