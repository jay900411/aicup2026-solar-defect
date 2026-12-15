# cls_ir_c3e.ps1 - C3 lean: M11 recipe (train + Tunghai crops, norm=image, no-context, 12 epochs) plus entity-balanced sampling
# of hotspot rows (spkit.entity_weights). Training labels and external data only (no leaderboard-derived labels). ASCII only.
# Steps: build hot-entity map (once) -> folds A/B/C + all (seed 0) -> all with seeds 1, 2 -> classify test crops (v5c crops_ir) with ep8 and ep12.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT' }
$Rel = "$Root\code_releases\c3e-20261116b"
$Code = "$Rel\src\spkit"
$Py = "$Root\envs\py311\python.exe"
$Crops = "$Root\data\derived\crops_rect_ext_tunghai"
$Groups = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$ScoreDir = "$Root\runs\research_20261116"
$Ent = "$ScoreDir\hot_entities_r08_manifest.json"
$Done = "$Root\logs\cls_ir_c3e.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) code=$Code"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
if (-not (Test-Path "$Crops\manifest_IR.csv")) { "DONE exit=4 stage=no_crops" | Out-File -Encoding ascii $Done; exit 4 }
New-Item -ItemType Directory -Force -Path $ScoreDir | Out-Null
if (-not (Test-Path $Ent)) {
  & $Py -B -X utf8 "$Rel\tools\build_hot_entities.py" --code "$Rel\src" --reshoot "$Root\runs\research_20261114\train_ir_reshoot.json" --train-root "$Root\data\train\9_16_train_set\train" --out $Ent --manifest "$Crops\manifest_IR.csv" 2>&1 | ForEach-Object { "$_" }
  $t = $LASTEXITCODE
  if ($t -ne 0) { "DONE exit=$t stage=entities" | Out-File -Encoding ascii $Done; exit $t }
}
$runs = @(@('A', 0), @('B', 0), @('C', 0), @('all', 0), @('all', 1), @('all', 2))
foreach ($r in $runs) {
  $f = $r[0]; $s = $r[1]
  $Out = "$Root\runs\cls\ir_c3e_fold$f" + $(if ($s -gt 0) { "_s$s" } else { "" })
  if (Test-Path $Out) { "DONE exit=5 stage=out_exists_$f$s" | Out-File -Encoding ascii $Done; exit 5 }
  if ($f -eq 'all') {
    & $Py -B -X utf8 "$Code\train_cls.py" --crops $Crops --mod IR --groups $Groups --train-all --out $Out --epochs 12 --bs 128 --no-context --norm image --save-epochs 4,8,12 --seed $s --entity-json $Ent 2>&1 | ForEach-Object { "$_" }
  } else {
    & $Py -B -X utf8 "$Code\train_cls.py" --crops $Crops --mod IR --groups $Groups --fold $f --out $Out --epochs 12 --bs 128 --no-context --norm image --save-epochs 4,8,12 --seed $s --entity-json $Ent 2>&1 | ForEach-Object { "$_" }
  }
  $t = $LASTEXITCODE
  if ($t -ne 0) { "DONE exit=$t stage=train_$f$s" | Out-File -Encoding ascii $Done; exit $t }
}
foreach ($m in @(@('ir_c3e_foldall', 'c3e'), @('ir_c3e_foldall_s1', 'c3e_s1'), @('ir_c3e_foldall_s2', 'c3e_s2'))) {
  foreach ($ep in @(8, 12)) {
    & $Py -B -X utf8 "$Code\classify_crops.py" --weights "$Root\runs\cls\$($m[0])\ep$ep.pt" --crops "$Root\runs\submit\v5c\crops_ir" --mod IR --out "$ScoreDir\cls_ir_$($m[1])_ep$ep.json" 2>&1 | ForEach-Object { "$_" }
    $c = $LASTEXITCODE
    if ($c -ne 0) { "DONE exit=$c stage=classify_$($m[1])_ep$ep" | Out-File -Encoding ascii $Done; exit $c }
  }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=all" | Out-File -Encoding ascii $Done
exit 0
