# selftrain_seg0_r9t.ps1 - r9t: the r9b leak-free co-training recipe with two changes: the start checkpoint is the Tunghai
# treatment all-data ep8 model, and the source crops include the Tunghai crops (data\derived\crops_rect_ext_tunghai).
# Runs the all-label model and 8 leave-one-band-out models in sequence (one GPU stream). ASCII only.
$ErrorActionPreference = 'Continue'
$Root = $env:SP_ROOT; if (-not $Root) { $spWalk = $PSScriptRoot; while ($spWalk -and -not (Test-Path -LiteralPath (Join-Path $spWalk 'envs\py311\python.exe'))) { $spWalk = Split-Path -Parent $spWalk }; $Root = $spWalk }; if (-not $Root) { throw 'project root not found: set SP_ROOT to the folder that holds data, runs and envs' }
$Code = "$Root\code_releases\selftrain-20261113t"
$Py = "$Root\envs\py311\python.exe"
$Done = "$Root\logs\selftrain_seg0_r9t.DONE"
$env:TEMP = "$Root\cache\tmp"; $env:TMP = "$Root\cache\tmp"
Set-Location $Root
Write-Output "[start] $(Get-Date -Format s) code=$Code"
if (Test-Path $Done) { Write-Output 'old DONE exists; refusing to start'; exit 3 }
$Common = @('--epochs', '4', '--bs', '512', '--workers', '8', '--seed', '0', '--base', 'runs\cls\ir_tg_t_foldall\ep8.pt', '--src-crops', 'data\derived\crops_rect_ext_tunghai',
  '--norm', 'image', '--pseudo-source', 'runs\research_20261112\cls_ir_norm_ep8.json', '--pos-top', '600', '--neg-frac', '0.8', '--hard-negatives',
  '--extra-negatives', 'runs\selftrain_seg0_r6_extra_neg.json', '--extra-positives', 'runs\cotrain_extra_pos.json',
  '--fold-file', 'runs\research_20261113\seg0_folds_spectral4.json', '--purge-clusters', 'runs\research_20261113\seg0_clusters_r08.json')
foreach ($b in @('full', 'c05', 'agree', 'dis', 'vlm2', 'rm105', 'c210', 'v9c', 'st129')) {
  $Out = "runs\selftrain_seg0_r9t_$b"
  if (Test-Path "$Root\$Out") { "DONE exit=5 stage=out_exists_$b" | Out-File -Encoding ascii $Done; exit 5 }
  if ($b -eq 'full') {
    & $Py -B -X utf8 "$Code\selftrain_seg0.py" --out $Out @Common 2>&1 | ForEach-Object { "$_" }
  } else {
    & $Py -B -X utf8 "$Code\selftrain_seg0.py" --out $Out @Common --lobo-positions "runs\research_20261113\lobo\band_$b.json" 2>&1 | ForEach-Object { "$_" }
  }
  $t = $LASTEXITCODE
  if ($t -ne 0) { "DONE exit=$t stage=$b" | Out-File -Encoding ascii $Done; exit $t }
}
Write-Output "[exit] 0 $(Get-Date -Format s)"
"DONE exit=0 stage=full" | Out-File -Encoding ascii $Done
exit 0
