# cls_ir_ext_ab_m9a.ps1 - treatment arm of the external-data A/B (M9): IR hotspot classifier, module-only (--no-context),
# the 4 extra features zeroed (--no-feat, because external crops have no full frame), per-image median/MAD normalization
# (--norm image), 12 epochs, bs 128, plus 19,497 external crops (group EXT, train only): Zenodo sUAS (CC BY 4.0) and InfraredSolarModules (MIT).
# Run 1: fold A (G04 held out) -> gray holdout check (tier 3). Run 2: all training data -> score the v5c test crops
# with ep8 and ep12 for the seg-0 band checks (tiers 1 and 2). ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\extcls-20261113a\src\spkit"
$Py = "$Root\envs\py311\python.exe"
$Crops = "$Root\data\derived\crops_rect_ext_m9a"
$Groups = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$OutA = "$Root\runs\cls\ir_ext_ab_m9a_foldA"
$OutAll = "$Root\runs\cls\ir_ext_ab_m9a_all"
$ScoreDir = "$Root\runs\research_20261113"
$Done = "$Root\logs\cls_ir_ext_ab_m9a.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) code=$Code"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
if ((Test-Path $OutA) -or (Test-Path $OutAll)) { "DONE exit=5 stage=out_exists" | Out-File -Encoding ascii $Done; exit 5 }
& $Py -B -X utf8 "$Code\train_cls.py" --crops $Crops --mod IR --groups $Groups --fold A --out $OutA --epochs 12 --bs 128 --no-context --no-feat --norm image --save-epochs 4,8,12 2>&1 | ForEach-Object { "$_" }
$t = $LASTEXITCODE
if ($t -ne 0) { "DONE exit=$t stage=train_foldA" | Out-File -Encoding ascii $Done; exit $t }
& $Py -B -X utf8 "$Code\train_cls.py" --crops $Crops --mod IR --groups $Groups --train-all --out $OutAll --epochs 12 --bs 128 --no-context --no-feat --norm image --save-epochs 4,8,12 2>&1 | ForEach-Object { "$_" }
$t = $LASTEXITCODE
if ($t -ne 0) { "DONE exit=$t stage=train_all" | Out-File -Encoding ascii $Done; exit $t }
New-Item -ItemType Directory -Force -Path $ScoreDir | Out-Null
foreach ($ep in @(8, 12)) {
  & $Py -B -X utf8 "$Code\classify_crops.py" --weights "$OutAll\ep$ep.pt" --crops "$Root\runs\submit\v5c\crops_ir" --mod IR --out "$ScoreDir\cls_ir_ext_ab_m9a_ep$ep.json" 2>&1 | ForEach-Object { "$_" }
  $c = $LASTEXITCODE
  if ($c -ne 0) { "DONE exit=$c stage=classify_ep$ep" | Out-File -Encoding ascii $Done; exit $c }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
