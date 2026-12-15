# cls_ir_tg_t_seeds.ps1 - seeds 1 and 2 of the Tunghai treatment recipe (same flags as cls_ir_tg_t.ps1). Param -Part all:
# all-data models + scoring of the v5c test crops with ep8; -Part folds: folds A, B, C. Two parts can run in parallel. ASCII only.
param([string]$Part = 'all')
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\extcls-20261113a\src\spkit"
$Py = "$Root\envs\py311\python.exe"
$Crops = "$Root\data\derived\crops_rect_ext_tunghai"
$Groups = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$ScoreDir = "$Root\runs\research_20261113"
$Done = "$Root\logs\cls_ir_tg_t_seeds_$Part.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) part=$Part"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
foreach ($s in @(1, 2)) {
  if ($Part -eq 'all') {
    $Out = "$Root\runs\cls\ir_tg_t_s${s}_foldall"
    if (Test-Path $Out) { "DONE exit=5 stage=out_exists_$s" | Out-File -Encoding ascii $Done; exit 5 }
    & $Py -B -X utf8 "$Code\train_cls.py" --crops $Crops --mod IR --groups $Groups --train-all --out $Out --epochs 12 --bs 128 --no-context --norm image --save-epochs 8,12 --seed $s 2>&1 | ForEach-Object { "$_" }
    $t = $LASTEXITCODE
    if ($t -ne 0) { "DONE exit=$t stage=train_all_s$s" | Out-File -Encoding ascii $Done; exit $t }
    & $Py -B -X utf8 "$Code\classify_crops.py" --weights "$Out\ep8.pt" --crops "$Root\runs\submit\v5c\crops_ir" --mod IR --out "$ScoreDir\cls_ir_tg_t_s${s}_ep8.json" 2>&1 | ForEach-Object { "$_" }
    $c = $LASTEXITCODE
    if ($c -ne 0) { "DONE exit=$c stage=classify_s$s" | Out-File -Encoding ascii $Done; exit $c }
  } else {
    foreach ($f in @('A', 'B', 'C')) {
      $Out = "$Root\runs\cls\ir_tg_t_s${s}_fold$f"
      if (Test-Path $Out) { "DONE exit=5 stage=out_exists_${s}_$f" | Out-File -Encoding ascii $Done; exit 5 }
      & $Py -B -X utf8 "$Code\train_cls.py" --crops $Crops --mod IR --groups $Groups --fold $f --out $Out --epochs 12 --bs 128 --no-context --norm image --save-epochs 8,12 --seed $s 2>&1 | ForEach-Object { "$_" }
      $t = $LASTEXITCODE
      if ($t -ne 0) { "DONE exit=$t stage=train_s${s}_fold$f" | Out-File -Encoding ascii $Done; exit $t }
    }
  }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
