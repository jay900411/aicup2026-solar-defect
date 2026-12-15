# cls_ir_noctx_norm_all.ps1 - IR hotspot classifier, module-only, trained on all training data with per-image
# median/MAD input normalization (--norm image). Same recipe as runs\cls\ir_rect_noctx_all (12 epochs, bs 128) except --norm.
# Reason: seg-0 pseudo-color frames are auto-stretched per image, training gray frames are not; the 11/06 cross-flight
# check of --norm image used gray-only folds and could not measure that difference. After training, scores the v5c
# test crops with ep8 and ep12 for the seg-0 band check. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\combo-b111890\src\spkit"
$Py = "$Root\envs\py311\python.exe"
$Out = "$Root\runs\cls\ir_rect_noctx_norm_all"
$Done = "$Root\logs\cls_ir_noctx_norm_all.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) code=$Code"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
if (Test-Path $Out) { "DONE exit=5 stage=out_exists" | Out-File -Encoding ascii $Done; exit 5 }
& $Py -B -X utf8 "$Code\train_cls.py" --crops "$Root\data\derived\crops_rect" --mod IR --groups "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv" --train-all --out $Out --epochs 12 --bs 128 --no-context --norm image --save-epochs 4,8,12 2>&1 | ForEach-Object { "$_" }
$t = $LASTEXITCODE
if ($t -ne 0) { "DONE exit=$t stage=train" | Out-File -Encoding ascii $Done; exit $t }
New-Item -ItemType Directory -Force -Path "$Root\runs\research_20261112" | Out-Null
foreach ($ep in @(8, 12)) {
  & $Py -B -X utf8 "$Code\classify_crops.py" --weights "$Out\ep$ep.pt" --crops "$Root\runs\submit\v5c\crops_ir" --mod IR --out "$Root\runs\research_20261112\cls_ir_norm_ep$ep.json" 2>&1 | ForEach-Object { "$_" }
  $c = $LASTEXITCODE
  if ($c -ne 0) { "DONE exit=$c stage=classify_ep$ep" | Out-File -Encoding ascii $Done; exit $c }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
