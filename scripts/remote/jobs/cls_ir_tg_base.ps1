# cls_ir_tg_base.ps1 - baseline arm of the Tunghai A/B (M11): IR hotspot classifier, module-only (--no-context),
# per-image median/MAD normalization (--norm image), the 4 extra features kept, 12 epochs, bs 128, training crops only.
# Folds A, B, C (each training group held out once) for the 3-fold cross-flight check. The all-data baseline is the existing
# runs\cls\ir_rect_noctx_norm_all (same flags). ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\extcls-20261113a\src\spkit"
$Py = "$Root\envs\py311\python.exe"
$Crops = "$Root\data\derived\crops_rect"
$Groups = "$Root\data\supplement\SolarDefectDataset_supplement\train_groups.csv"
$Done = "$Root\logs\cls_ir_tg_base.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) code=$Code"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
foreach ($f in @('A', 'B', 'C')) {
  $Out = "$Root\runs\cls\ir_tg_base_fold$f"
  if (Test-Path $Out) { "DONE exit=5 stage=out_exists_$f" | Out-File -Encoding ascii $Done; exit 5 }
  & $Py -B -X utf8 "$Code\train_cls.py" --crops $Crops --mod IR --groups $Groups --fold $f --out $Out --epochs 12 --bs 128 --no-context --norm image --save-epochs 4,8,12 2>&1 | ForEach-Object { "$_" }
  $t = $LASTEXITCODE
  if ($t -ne 0) { "DONE exit=$t stage=train_fold$f" | Out-File -Encoding ascii $Done; exit $t }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
