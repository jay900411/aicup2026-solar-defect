# cls_ir_norm_variants_r1.ps1 - research loop round 1 on the per-image-normalized IR classifier (training labels only):
#   (1) score the v5c test crops with the existing ep4 (for an ep4/ep8/ep12 ensemble);
#   (2) two more seeds of the same recipe (module-only, --norm image, 12 epochs), scored at ep8 and ep12;
#   (3) the same recipe with the context channel (no --no-context), scored at ep8 and ep12.
# Each output is checked afterwards against the nine seg-0 bands with tools/seg0_score_eval.py. ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\combo-b111890\src\spkit"
$Py = "$Root\envs\py311\python.exe"
$Res = "$Root\runs\research_20261112"
$Done = "$Root\logs\cls_ir_norm_variants_r1.DONE"
$Groups = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s)"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
function Classify($w, $out) {
  & $Py -B -X utf8 "$Code\classify_crops.py" --weights $w --crops "$Root\runs\submit\v5c\crops_ir" --mod IR --out $out 2>&1 | ForEach-Object { "$_" }
  return $LASTEXITCODE
}
$c = Classify "$Root\runs\cls\ir_rect_noctx_norm_all\ep4.pt" "$Res\cls_ir_norm_ep4.json"
if ($c -ne 0) { "DONE exit=$c stage=classify_ep4" | Out-File -Encoding ascii $Done; exit $c }
foreach ($s in @(1, 2)) {
  $Out = "$Root\runs\cls\ir_rect_noctx_norm_all_s$s"
  if (Test-Path $Out) { "DONE exit=5 stage=out_exists_s$s" | Out-File -Encoding ascii $Done; exit 5 }
  & $Py -B -X utf8 "$Code\train_cls.py" --crops "$Root\data\derived\crops_rect" --mod IR --groups $Groups --train-all --out $Out --epochs 12 --bs 128 --no-context --norm image --seed $s --save-epochs 8,12 2>&1 | ForEach-Object { "$_" }
  $t = $LASTEXITCODE
  if ($t -ne 0) { "DONE exit=$t stage=train_s$s" | Out-File -Encoding ascii $Done; exit $t }
  foreach ($ep in @(8, 12)) {
    $c = Classify "$Out\ep$ep.pt" "$Res\cls_ir_norm_s${s}_ep$ep.json"
    if ($c -ne 0) { "DONE exit=$c stage=classify_s${s}_ep$ep" | Out-File -Encoding ascii $Done; exit $c }
  }
}
$Out = "$Root\runs\cls\ir_rect_ctx_norm_all"
if (Test-Path $Out) { "DONE exit=5 stage=out_exists_ctx" | Out-File -Encoding ascii $Done; exit 5 }
& $Py -B -X utf8 "$Code\train_cls.py" --crops "$Root\data\derived\crops_rect" --mod IR --groups $Groups --train-all --out $Out --epochs 12 --bs 128 --norm image --save-epochs 8,12 2>&1 | ForEach-Object { "$_" }
$t = $LASTEXITCODE
if ($t -ne 0) { "DONE exit=$t stage=train_ctx" | Out-File -Encoding ascii $Done; exit $t }
foreach ($ep in @(8, 12)) {
  $c = Classify "$Out\ep$ep.pt" "$Res\cls_ir_ctx_norm_ep$ep.json"
  if ($c -ne 0) { "DONE exit=$c stage=classify_ctx_ep$ep" | Out-File -Encoding ascii $Done; exit $c }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
